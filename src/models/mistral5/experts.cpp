// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/file_expert_source.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
}  // namespace

struct Experts::Impl {
    core::FileExpertSource src;
    std::unique_ptr<cpu::ExpertPool> pool;
    int n_layers = 0, n_expert = 0, k = 0, width = 0;
    bool off = true;
    // placement, written between windows: the device tables and their pinned staging
    unsigned long long* d_tab = nullptr;
    unsigned long long* h_tab = nullptr;
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    bool tables = false;
    // the windows' choices: device [layer][kMoePairs] and pinned host; the rows of the window whose log is pending
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    // mapped: the bell, the experts' inputs [kRows][width], the choices [kMoePairs], the host's rows [kMoePairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [kRows][kNativeActBytes]
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    std::vector<int32_t> uniq;
    std::vector<const uint8_t*> blobs;
    std::unique_ptr<bool[]> pending;
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;
    std::atomic<int64_t> lookups{0}, cpu_pairs{0};

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_log) cudaFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs. The blobs come from the source: in place in the mapped pack (its
    // pages read as the pool touches them), or read into the application cache.
    void run(int layer, int rows) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        std::fill(job_of.begin(), job_of.end(), -1);
        int nu = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || on_card[base + e] || job_of[(size_t) e] != -1) continue;
            job_of[(size_t) e] = nu;
            uniq[(size_t) nu++] = e;
        }
        if (nu == 0) return;
        src.advise_cpu(layer, uniq.data(), nu);
        if (!src.layer_blobs_start(layer, uniq.data(), nu, blobs.data(), pending.get())) {
            fail("layer " + std::to_string(layer) + ": an expert's bytes could not be read");
            return;
        }
        for (int i = 0; i < nu; ++i)
            if (pending[(size_t) i]) src.blob_wait(i);
        // a job per (expert, up to MAXT of its rows); job_of maps the expert to its blob's index, then to its open job
        std::vector<int>& open = job_of;   // reused: the expert's open job, -1 before its first
        std::vector<int> blob_of(uniq.begin(), uniq.begin() + nu);
        std::fill(open.begin(), open.end(), -1);
        bool quant[kRows] = {};
        int nj = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (e < 0 || e >= n_expert || on_card[base + e]) continue;
            int& j = open[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                int bi = 0;
                while (blob_of[(size_t) bi] != e) ++bi;
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blobs[(size_t) bi];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[r] = true;
        }
        cpu_pairs.fetch_add(n, std::memory_order_relaxed);
        const cpu::NativeFmt& f = cpu::expert_layout().fmt[(size_t) layer];
        for (int r = 0; r < rows; ++r)
            if (quant[r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        pool->start_split_multi_native(f, jobs.data(), nj);
        pool->finish_split_multi_native();
    }

    void serve() {
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16));
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    // The placement into the tables: every expert off the card for now.
    bool place(cudaStream_t stream, std::string& err) {
        if (tables) return true;
        std::memset(h_tab, 0, (size_t) n_layers * n_expert * sizeof(unsigned long long));
        std::fill(on_card.begin(), on_card.end(), 0);
        tables = true;
        if (const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, (size_t) n_layers * n_expert * sizeof(unsigned long long),
                                                   cudaMemcpyHostToDevice, stream);
            ce != cudaSuccess) {
            err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // The pending window's choices counted.
    bool learn(cudaStream_t stream, std::string& err) {
        if (!place(stream, err)) return false;
        if (log_rows <= 0) return true;
        lookups.fetch_add((int64_t) log_rows * k * n_layers, std::memory_order_relaxed);
        log_rows = 0;
        return true;
    }
};

Experts::Experts() : impl_(std::make_unique<Impl>()) {}
Experts::~Experts() = default;

std::unique_ptr<Experts> Experts::make(const Mistral5Model& m, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const program::CommonOptions& o = m.options();
    const int n_layers = (int) m.pack().experts.size();
    if (g.n_used * kRows > kMoePairs || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<Experts> out(new Experts());
    Impl& p = *out->impl_;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    if (o.direct_cache_bytes > 0) p.src.set_direct_cache(o.direct_cache_bytes);
    if (!p.src.open(m.pack().experts_range, n_layers, g.n_expert, err)) return nullptr;
    const int workers = cpu::start_pool_workers(o.pool_workers, o.pool_affinity_given, o.pool_affinity);
    p.pool = std::make_unique<cpu::ExpertPool>(workers, o.pool_affinity);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.jobs.resize((size_t) kMoePairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.uniq.assign((size_t) kMoePairs, 0);
    p.blobs.assign((size_t) kMoePairs, nullptr);
    p.pending.reset(new bool[(size_t) kMoePairs]());
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) kRows * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * kMoePairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, (size_t) p.n_layers * kMoePairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) kRows * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) kMoePairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    *p.bell = MoeBell{};
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    p.server = std::thread([&p] { p.serve(); });
    basalt::log::info("basalt mistral5", "experts: computed by the CPU pool (%d workers) from the pack%s", p.pool->workers(),
                      o.direct_cache_bytes > 0 ? " through the application cache" : " (mapped)");
    return out;
}

bool Experts::off_card() const { return impl_->off; }
const unsigned long long* Experts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

bool Experts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.wake();
    return p.learn(stream, err);
}

void Experts::ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream);
    if (const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) l * kMoePairs, ids, (size_t) rows * p.k * sizeof(int32_t),
                                               cudaMemcpyDeviceToDevice, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

void Experts::merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void Experts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    p.log_rows = rows;
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * kMoePairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
}

bool Experts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

int64_t Experts::lookups() const { return impl_->lookups.load(std::memory_order_relaxed); }
int64_t Experts::card_pairs() const { return 0; }
int64_t Experts::cpu_pairs() const { return impl_->cpu_pairs.load(std::memory_order_relaxed); }
cpu::ExpertPool* Experts::pool() const { return impl_->pool.get(); }

}  // namespace basalt::models::mistral5
