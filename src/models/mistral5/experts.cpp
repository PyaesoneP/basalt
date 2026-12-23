// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/file_expert_source.hpp"
#include "basalt/core/resident_copy.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/stager.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/options.hpp"

#include <algorithm>
#include <sys/resource.h>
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
// Without a profile the VRAM tier takes at most this many of the experts a window routed, read while the next runs.
constexpr int kAdmitPerWindow = 16;

struct Fill {
    int32_t layer, expert, slot;
};
}  // namespace

struct Experts::Impl {
    core::FileExpertSource src;
    std::unique_ptr<cpu::ExpertPool> pool;
    int n_layers = 0, n_expert = 0, k = 0, width = 0;
    // the layers windows run: the model's (fwd_layers) and the MTP block's after them while it drafts; the pack's MTP
    // layer is not live without the drafter
    int fwd_layers = 0, live_layers = 0;
    bool off = true;   // some live layer's expert is off the card (place)
    // placement, written between windows: the device tables and their pinned staging
    unsigned long long* d_tab = nullptr;
    unsigned long long* h_tab = nullptr;
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    bool tables = false;
    // the windows' choices: device [layer][kMoePairs] and pinned host (the MTP layer's holds draft step j's at row j);
    // the model's rows and the draft steps of the pending log, and its read-back's event
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0, log_drafts = 0;
    cudaEvent_t log_ev = nullptr;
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
    std::atomic<int64_t> cpu_pairs{0};
    // the doorbell thread's time: its blobs' reads (start and waits) and the pool, and its visits
    std::atomic<int64_t> read_ns{0}, pool_ns{0}, visits{0};
    // the pool's visits split by whether the process took a major fault during them (a page of the pack read from the
    // drive): visits, wall ns and pairs of each kind, and the faults
    std::atomic<int64_t> fault_visits{0}, fault_ns{0}, fault_pairs{0}, clean_ns{0}, clean_pairs{0}, faults{0};
    int64_t card_pairs = 0;
    // the VRAM tier: res[pair] the slot the tables publish (-1: off the card), the fills in flight and the loan
    core::ExpertCache cache;
    std::vector<int32_t> res;
    std::vector<std::pair<int32_t, int32_t>> profile;   // ranked, empty without one
    std::vector<double> heat;                            // the routing counted, for --expert-profile-save
    std::string profile_save;
    bool save_foreign = false;   // --expert-profile-save names another model's profile: never written over
    uint64_t blob_bytes = 0;
    int64_t least = 0;                                   // the slots once fit_card took all it may
    int64_t lend_from = -1;                              // the loan's first slot (-1: no loan)
    std::vector<Fill> lent;                              // the experts the loan took out, read back by give_back
    std::vector<Fill> away;                              // the experts of the slots fit_card gave up, read back into them
    std::vector<Fill> filling;                           // fills in flight, published once landed
    std::thread filler;
    bool fill_ok = true;
    std::unique_ptr<prefill::Stager> stager;
    cudaStream_t fill_st = nullptr;
    cudaEvent_t fill_ev = nullptr;
    int device = 0;
    int64_t want_slots = 0;
    uint64_t ram_budget = 0;   // --resident-budget-gib
    // the staged PCIe share: staging slots (reserved in open_card before the cache is sized), the host-RAM
    // addresses per expert (device table + pinned host copy for the doorbell thread), the per-miss-count choice
    // (host copy + device), the live tables, and the doorbell thread's staged marks
    uint8_t* stage_buf = nullptr;
    unsigned long long* d_stage_src = nullptr;
    unsigned long long* h_stage_src = nullptr;
    int32_t* d_stage_k = nullptr;
    int32_t* d_stage_k0 = nullptr;   // the all-zero choice (one-row windows: nothing staged, see stage_plan)
    unsigned long long* d_eff = nullptr;
    int32_t* d_kind = nullptr;      // [kMoePairs] the last plan's tiers
    cudaStream_t stage_st = nullptr;   // the copy's high-priority stream, forked from the window's
    cudaEvent_t st_fork = nullptr, st_join = nullptr;
    std::vector<int32_t> stage_k_host;   // [kMoePairs + 1]
    int stage_slots = 0;                 // slots allocated (0: no share)
    int stage_slots_want = 0;            // planned in make (the session's prompt room counts these)
    int64_t stage_stride = 0;
    uint64_t stage_gen = ~0ull;          // places_generation the pinned copy was read at
    std::atomic<int64_t> staged_pairs{0};
    std::vector<uint8_t> stage_mark;     // [n_expert], the doorbell thread's staged set of the layer it runs
    std::vector<int32_t> stage_list;     // the marked experts, for the next call's clear

    bool stage_on() const { return stage_buf != nullptr && d_stage_src != nullptr; }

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
        if (filler.joinable()) filler.join();
        stager.reset();
        if (stage_st) cudaStreamSynchronize(stage_st), cudaStreamDestroy(stage_st);
        if (st_fork) cudaEventDestroy(st_fork);
        if (st_join) cudaEventDestroy(st_join);
        if (fill_st) cudaStreamSynchronize(fill_st), cudaStreamDestroy(fill_st);
        if (fill_ev) cudaEventDestroy(fill_ev);
        if (log_ev) cudaEventDestroy(log_ev);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_log) cudaFree(d_log);
        if (stage_buf) cudaFree(stage_buf);
        if (d_stage_src) cudaFree(d_stage_src);
        if (d_stage_k) cudaFree(d_stage_k);
        if (d_stage_k0) cudaFree(d_stage_k0);
        if (d_eff) cudaFree(d_eff);
        if (d_kind) cudaFree(d_kind);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log, (void*) h_stage_src})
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

    // The doorbell thread's copy of moe_stage's split for this layer's published pairs: the staged experts marked
    // in stage_mark. The device kernel made the same choice from the same ids (the ring published them), the
    // residency snapshot (on_card) and the pinned stage_src copy, before the ring - so the set computed here is
    // the set the card staged, and a staged expert is skipped here exactly when the card computed it. The pinned
    // stage_src copy is rewritten only between windows (begin_window, stage_places), when no ring is in flight.
    void staged_set(int layer, const int32_t* ids, int n, int rows) {
        for (int32_t e : stage_list) stage_mark[(size_t) e] = 0;
        stage_list.clear();
        if (!stage_on() || rows <= 1) return;   // one-row windows stage nothing (stage_plan's zero choice)
        const size_t base = (size_t) layer * n_expert;
        int32_t firsts[kMoePairs];
        int fpos[kMoePairs];
        int nf = 0;   // distinct misses and their first entries, in routing order
        for (int p = 0; p < n; ++p) {
            const int e = ids[p];
            if (e < 0 || e >= n_expert || on_card[base + e]) continue;
            bool seen = false;
            for (int i = 0; i < nf; ++i) seen = seen || firsts[i] == e;
            if (!seen) {
                firsts[nf] = e;
                fpos[nf] = p;
                ++nf;
            }
        }
        const int sel = stage_k_host[(size_t) nf];
        if (sel <= 0) return;
        int32_t elig[kMoePairs];
        int ne = 0;   // the eligible firsts: a host-RAM blob, and no other entry of theirs in the same token
        for (int i = 0; i < nf; ++i) {
            const int e = firsts[i];
            if (h_stage_src[base + e] == 0) continue;
            bool dup = false;
            for (int j = 0; j < n; ++j)
                if (j != fpos[i] && ids[j] == e && j / k == fpos[i] / k) dup = true;
            if (!dup) elig[ne++] = e;
        }
        for (int i = std::max(0, ne - sel); i < ne; ++i) {   // the last sel, in routing order
            stage_mark[(size_t) elig[i]] = 1;
            stage_list.push_back(elig[i]);
        }
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs. The blobs come from the source: in place in the mapped pack (its
    // pages read as the pool touches them), or read into the application cache.
    void run(int layer, int rows) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        staged_set(layer, ids_m, n, rows);
        std::fill(job_of.begin(), job_of.end(), -1);
        int nu = 0;
        int64_t staged_here = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p];
            if (e < 0 || e >= n_expert || on_card[base + e]) continue;
            if (stage_mark[(size_t) e]) {
                ++staged_here;   // the card staged and computed this pair
                continue;
            }
            if (job_of[(size_t) e] != -1) continue;
            job_of[(size_t) e] = nu;
            uniq[(size_t) nu++] = e;
        }
        if (staged_here) staged_pairs.fetch_add(staged_here, std::memory_order_relaxed);
        if (nu == 0) return;
        const auto t0 = std::chrono::steady_clock::now();
        visits.fetch_add(1, std::memory_order_relaxed);
        src.advise_cpu(layer, uniq.data(), nu);
        if (!src.layer_blobs_start(layer, uniq.data(), nu, blobs.data(), pending.get())) {
            fail("layer " + std::to_string(layer) + ": an expert's bytes could not be read");
            return;
        }
        for (int i = 0; i < nu; ++i)
            if (pending[(size_t) i]) src.blob_wait(i);
        const auto t1 = std::chrono::steady_clock::now();
        read_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(), std::memory_order_relaxed);
        // a job per (expert, up to MAXT of its rows); job_of maps the expert to its blob's index, then to its open job
        std::vector<int>& open = job_of;   // reused: the expert's open job, -1 before its first
        std::vector<int> blob_of(uniq.begin(), uniq.begin() + nu);
        std::fill(open.begin(), open.end(), -1);
        bool quant[kRows] = {};
        int nj = 0;
        int64_t off_pairs = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (e < 0 || e >= n_expert || on_card[base + e] || stage_mark[(size_t) e]) continue;
            int& j = open[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                int bi = 0;
                while (blob_of[(size_t) bi] != e) ++bi;
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blobs[(size_t) bi];
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            ++off_pairs;
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[r] = true;
        }
        cpu_pairs.fetch_add(off_pairs, std::memory_order_relaxed);
        const cpu::NativeFmt& f = cpu::expert_layout().fmt[(size_t) layer];
        for (int r = 0; r < rows; ++r)
            if (quant[r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        rusage ru0{}, ru1{};
        getrusage(RUSAGE_SELF, &ru0);
        pool->start_split_multi_native(f, jobs.data(), nj);
        pool->finish_split_multi_native();
        getrusage(RUSAGE_SELF, &ru1);
        const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t1).count();
        pool_ns.fetch_add(ns, std::memory_order_relaxed);
        const int64_t mf = (int64_t) (ru1.ru_majflt - ru0.ru_majflt);
        if (mf > 0) {
            fault_visits.fetch_add(1, std::memory_order_relaxed);
            fault_ns.fetch_add(ns, std::memory_order_relaxed);
            fault_pairs.fetch_add(off_pairs, std::memory_order_relaxed);
            faults.fetch_add(mf, std::memory_order_relaxed);
        } else {
            clean_ns.fetch_add(ns, std::memory_order_relaxed);
            clean_pairs.fetch_add(off_pairs, std::memory_order_relaxed);
        }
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

    // The staged share's host-RAM addresses (a mapped, 16-byte aligned copy or 0), read again when the RAM copy's
    // places moved (places_generation): between windows, on the window's stream ahead of it, so the copy queues
    // before the window's graph and a replay reads the table this read wrote. Only a generation change rewrites
    // the pinned host copy the doorbell thread derives its split from, and no move runs mid-read here.
    bool stage_places(cudaStream_t stream, std::string& err) {
        if (!stage_on()) return true;
        const uint64_t gen = src.places_generation();
        if (gen == stage_gen) return true;
        const size_t n = (size_t) n_layers * n_expert;
        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            const unsigned long long p =
                (unsigned long long) src.device_alias((int64_t) (i / (size_t) n_expert), (int64_t) (i % (size_t) n_expert));
            const unsigned long long v = (p & 15ull) == 0 ? p : 0ull;
            changed = changed || h_stage_src[i] != v;
            h_stage_src[i] = v;
        }
        stage_gen = gen;
        if (changed && cudaMemcpyAsync(d_stage_src, h_stage_src, n * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                                       stream) != cudaSuccess) {
            err = std::string("mistral5: the staged share's addresses: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        return true;
    }

    // The placement into the tables: res's slots, the loan's left out; `off` when a live layer's expert is not there.
    bool place(cudaStream_t stream, std::string& err) {
        const size_t n = (size_t) n_layers * n_expert, live = (size_t) live_layers * n_expert;
        bool some_off = false;
        for (size_t i = 0; i < n; ++i) {
            const int32_t s = res.empty() ? -1 : res[i];
            on_card[i] = s >= 0;
            h_tab[i] = s >= 0 ? (unsigned long long) cache.device_slot(s) : 0ull;
            some_off = some_off || (i < live && s < 0);
        }
        off = some_off;
        tables = true;
        if (const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, (size_t) n_layers * n_expert * sizeof(unsigned long long),
                                                   cudaMemcpyHostToDevice, stream);
            ce != cudaSuccess) {
            err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // `list`'s blobs read through the stager into their slots on fill_st, fill_ev recorded after (any thread).
    bool fill(const std::vector<Fill>& list) {
        if (list.empty()) return true;
        cudaSetDevice(device);
        std::vector<prefill::Stager::Job> js;
        js.reserve(list.size());
        for (const Fill& f : list) js.push_back(prefill::make_job(src, f.layer, f.expert, src.blob(f.layer, f.expert), blob_bytes));
        bool ok = true;
        for (size_t at = 0; at < list.size() && ok; at += 0xffff) {   // (a start takes up to 16 bits of jobs)
            const size_t n = std::min<size_t>(0xffff, list.size() - at);
            stager->start(std::vector<prefill::Stager::Job>(js.begin() + (ptrdiff_t) at, js.begin() + (ptrdiff_t) (at + n)));
            for (size_t j = 0; j < n; ++j) {
                const uint8_t* hb = stager->wait((int) j);
                if (cudaMemcpyAsync(cache.device_slot(list[at + j].slot), hb, blob_bytes, cudaMemcpyHostToDevice, fill_st) !=
                    cudaSuccess) {
                    ok = false;
                    break;
                }
                stager->issued_one((int) j, fill_st);
            }
            stager->finish();
        }
        return cudaEventRecord(fill_ev, fill_st) == cudaSuccess && ok;
    }

    // The slots backed whole, with the bytes past the last that the kernels' loads reach.
    int64_t live(int64_t slots, int64_t backed) const {
        return slots > 0 && cache.bytes_of(slots) + (int64_t) core::ExpertCache::kReadPast > backed ? slots - 1 : slots;
    }

    // The fills in flight landed: their experts into res.
    bool land(std::string& err) {
        if (filler.joinable()) filler.join();
        if (!fill_ok) {
            err = "mistral5: an expert's copy into the VRAM tier failed";
            return false;
        }
        if (filling.empty()) return true;
        if (cudaEventSynchronize(fill_ev) != cudaSuccess) {
            err = "mistral5: an expert's copy into the VRAM tier failed";
            return false;
        }
        for (const Fill& f : filling) res[(size_t) f.layer * n_expert + f.expert] = f.slot;
        filling.clear();
        return true;
    }

    // The pending window's choices counted: the routing's heat, the card's pairs; without a profile, the first
    // experts routed take the free slots of their layer (kAdmitPerWindow a window), read while the window runs.
    bool learn(cudaStream_t stream, std::string& err) {
        if (!land(err)) return false;
        if ((log_rows > 0 || log_drafts > 0) && cudaEventSynchronize(log_ev) != cudaSuccess) {
            err = "mistral5: the choice log's read-back failed";
            return false;
        }
        std::vector<Fill> admit;
        for (int l = 0; l < live_layers; ++l) {
            const int n = (l < fwd_layers ? log_rows : log_drafts) * k;
            const int32_t* ids = h_log + (size_t) l * kMoePairs;
            for (int p = 0; p < n; ++p) {
                const int e = ids[p];
                if (e < 0 || e >= n_expert) continue;
                const size_t i = (size_t) l * n_expert + e;
                heat[i] += 1.0;
                if (!res.empty() && res[i] >= 0) {
                    ++card_pairs;
                    continue;
                }
                if (!profile.empty() || !cache.valid() || (int) admit.size() >= kAdmitPerWindow) continue;
                if (cache.slot_of(l, e) != core::kNotResident) continue;   // (in flight)
                const int32_t s = cache.admit(l, e);
                if (s == core::kNotResident) continue;
                (s < live(cache.slots(), cache.mapped_bytes()) ? admit : away).push_back({(int32_t) l, (int32_t) e, s});
            }
        }
        log_rows = log_drafts = 0;
        if (!place(stream, err)) return false;
        if (!admit.empty()) {
            filling = admit;
            filler = std::thread([this] { fill_ok = fill(filling); });
        }
        return true;
    }

    // The tier's profile: --expert-profile-save's file when an earlier run wrote it, else --expert-profile.
    bool load_profile(const Options& o, std::string& err) {
        int64_t slots = 0;
        uint64_t bytes = 0;
        if (!o.expert_profile_save.empty() && platform::file_size(o.expert_profile_save, bytes) && bytes > 0) {
            std::string perr;
            if (core::read_expert_profile(core::FileRange(o.expert_profile_save), n_layers, n_expert, profile, slots, perr)) {
                basalt::log::info("basalt mistral5", "expert profile %s (learned): %zu ranked pairs",
                                  o.expert_profile_save.c_str(), profile.size());
                return true;
            }
            basalt::log::warn("basalt mistral5", "%s not used and not written over (%s): give this model its own "
                              "--expert-profile-save", o.expert_profile_save.c_str(), perr.c_str());
            save_foreign = true;
            profile.clear();
        }
        if (o.expert_profile.empty()) return true;
        if (!core::read_expert_profile(core::FileRange(o.expert_profile), n_layers, n_expert, profile, slots, err)) return false;
        basalt::log::info("basalt mistral5", "expert profile %s: %zu ranked pairs", o.expert_profile.c_str(), profile.size());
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
    p.fwd_layers = g.n_moe;
    p.live_layers = std::min(n_layers, g.n_moe + (m.mtp() ? 1 : 0));
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    if (o.direct_cache_bytes > 0) p.src.set_direct_cache(o.direct_cache_bytes);
    if (!p.src.open(m.pack().experts_range, n_layers, g.n_expert, err)) return nullptr;
    const int workers = cpu::start_pool_workers(o.pool_workers, o.pool_affinity_given, o.pool_affinity);
    p.pool = std::make_unique<cpu::ExpertPool>(workers, o.pool_affinity);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.stage_mark.assign((size_t) g.n_expert, 0);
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
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.log_ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    *p.bell = MoeBell{};
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    p.heat.assign(tab_n, 0.0);
    p.blob_bytes = cpu::expert_layout().blob_bytes(0);
    for (int l = 1; l < n_layers; ++l)
        if (cpu::expert_layout().blob_bytes(l) != p.blob_bytes) {
            err = "mistral5: the expert layers' blobs differ in size";
            return nullptr;
        }
    cudaGetDevice(&p.device);
    p.stager = std::make_unique<prefill::Stager>();
    if (!p.stager->init(p.blob_bytes, 8) || cudaStreamCreateWithFlags(&p.fill_st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.fill_ev, cudaEventDisableTiming) != cudaSuccess) {
        err = "mistral5: cannot set up the VRAM tier's reads";
        return nullptr;
    }
    const Options& mo = static_cast<const Options&>(o);
    p.profile_save = mo.expert_profile_save;
    p.want_slots = o.expert_cache;
    p.ram_budget = o.resident_budget;
    if (!p.load_profile(mo, err)) return nullptr;
    // The staged share's plan: staging slots in a 16-blob budget (whole 128-byte lines), only with a RAM copy to
    // stage from (--resident-budget-gib and the profile that fills it, as the copy's own gate in open_card). Per
    // distinct-miss count m, the staged count balances the pool's time for the rest against the copy's, both
    // reading host memory at once (the fork's cost model). The pool constant is not the fork's: a staged pair
    // saves the pool only its marginal latency on the layer's critical path, far below the blob's full
    // read+compute time, and one-row windows stage nothing at all (stage_plan's zero choice), where the pool
    // is latency-bound. Multi-row windows are throughput-bound and this table's balance applies.
    p.stage_stride = moe_stage_stride((int64_t) p.blob_bytes);
    const int planned_slots =
        (int) std::min<int64_t>(kMoeStageMax, 16 * (int64_t) p.blob_bytes / p.stage_stride);
    if (p.blob_bytes % 16 == 0 && planned_slots >= 1 && o.resident_budget > 0 && !p.profile.empty())
        p.stage_slots_want = planned_slots;
    p.stage_k_host.assign((size_t) kMoePairs + 1, 0);
    if (p.stage_slots_want > 0) {
        constexpr double kPoolBytesPerUs = 85e3, kLinkBytesPerUs = 18e3, kPoolFixUs = 15.0, kStageFixUs = 35.0;
        const double cpu_us = (double) p.blob_bytes / kPoolBytesPerUs, link_us = (double) p.blob_bytes / kLinkBytesPerUs;
        for (int m = 1; m <= kMoePairs; ++m) {
            double best = kPoolFixUs + m * cpu_us;
            for (int s = 1; s <= std::min(m, p.stage_slots_want); ++s) {
                const double t = std::max(kPoolFixUs + (m - s) * cpu_us, kStageFixUs + s * link_us);
                if (t < best) {
                    best = t;
                    p.stage_k_host[(size_t) m] = s;
                }
            }
        }
    }
    p.server = std::thread([&p] { p.serve(); });
    basalt::log::info("basalt mistral5", "experts: computed by the CPU pool (%d workers) from the pack%s", p.pool->workers(),
                      o.direct_cache_bytes > 0 ? " through the application cache" : " (mapped)");
    return out;
}

int64_t Experts::card_slots() const {
    const core::ExpertCache& c = impl_->cache;
    return c.valid() ? impl_->live(c.slots(), c.mapped_bytes()) : 0;
}
int64_t Experts::least_slots() const { return impl_->least; }

bool Experts::fit_card(uint64_t room, std::string& err) {
    Impl& p = *impl_;
    if (!p.cache.valid() || !p.cache.segmented()) return true;
    if (!p.land(err)) return false;
    const int64_t want = (int64_t) (room - std::min(room, (uint64_t) p.stage_slots * (uint64_t) p.stage_stride));
    const int64_t had = p.cache.mapped_bytes();
    // (a shrink keeps whole segments: down to the last that fits)
    const int64_t g = (int64_t) core::vmm::granularity(), keep = want / g * g;
    if (keep < had) {
        const int64_t slots = p.live(p.cache.slots_after_shrink(keep), keep);
        for (size_t i = 0; i < p.res.size(); ++i)
            if (p.res[i] >= slots) {
                p.away.push_back({(int32_t) (i / p.n_expert), (int32_t) (i % p.n_expert), p.res[i]});
                p.res[i] = -1;
            }
        if (!p.place(nullptr, err) || !p.cache.shrink(keep, err)) return false;   // (the shrink waits for the card)
    } else if (keep > had && had < p.cache.full_bytes() + (int64_t) core::ExpertCache::kReadPast) {
        std::string e;
        if (!p.cache.grow(keep, e))   // another program has it: the experts stay with the CPU
            basalt::log::warn("basalt mistral5", "the VRAM expert tier: %s", e.c_str());
        const int64_t now = p.cache.mapped_bytes(), slots = p.live(p.cache.slots(), now);
        // an empty slot holds finite values (ExpertCache::open)
        if (now > had && cudaMemset(p.cache.device_slot(0) + had, 0, (size_t) (now - had)) != cudaSuccess) {
            err = "zeroing the VRAM expert tier failed";
            return false;
        }
        std::vector<Fill> back, still;
        for (const Fill& f : p.away) (f.slot < slots ? back : still).push_back(f);
        if (!p.fill(back) || cudaEventSynchronize(p.fill_ev) != cudaSuccess) {
            err = "reading experts back into the VRAM tier failed";
            return false;
        }
        for (const Fill& f : back) p.res[(size_t) f.layer * p.n_expert + f.expert] = f.slot;
        p.away.swap(still);
        if (!p.place(nullptr, err)) return false;
    }
    const int64_t slots = card_slots();
    p.lend_from = slots >= p.n_expert ? slots - p.n_expert : -1;
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Experts::open_card(uint64_t room, uint64_t elastic, std::string& err) {
    Impl& p = *impl_;
    const uint64_t stride = (p.blob_bytes + 255) / 256 * 256;
    // The staged share's slots are reserved first (the session counted them in the prompt path's room, so the
    // prompt layer's loan keeps its room with staging too); the cache is sized in what is left. Staging is its
    // own allocation, never the cache's slots, so it cannot take a lent slot.
    int alloc_stage = p.stage_slots_want;
    uint64_t stage_bytes = (uint64_t) alloc_stage * (uint64_t) p.stage_stride;
    if (alloc_stage > 0 && room <= stage_bytes + stride) {
        alloc_stage = 0;
        stage_bytes = 0;
    }
    if (alloc_stage > 0) {
        if (cudaMalloc((void**) &p.stage_buf, (size_t) stage_bytes) == cudaSuccess) {
            basalt::log::info("basalt mistral5", "staged PCIe share: %d staging slots reserved (%.1f MiB)",
                              alloc_stage, (double) stage_bytes / 1048576.0);
        } else {
            cudaGetLastError();
            basalt::log::warn("basalt mistral5", "no staged PCIe share (the staging slots could not be reserved)");
            alloc_stage = 0;
            stage_bytes = 0;
        }
    }
    // (whole segments of the driver's granularity, the bytes the kernels read past the last slot among them)
    const uint64_t g = std::max<uint64_t>(core::vmm::granularity(), 1), whole = (room - stage_bytes) / g * g;
    int64_t slots = (int64_t) ((whole - std::min(whole, core::ExpertCache::kReadPast)) / stride);
    if (p.want_slots > 0) slots = std::min<int64_t>(slots, p.want_slots);   // --expert-cache N
    slots = std::min<int64_t>(slots, (int64_t) p.live_layers * p.n_expert);
    if (slots <= 0) {
        if (p.stage_buf) cudaFree(p.stage_buf), p.stage_buf = nullptr;
        basalt::log::warn("basalt mistral5", "no room on the card for a VRAM expert tier: every expert on the CPU");
        return true;
    }
    p.cache.set_elastic_tail(elastic > 0 ? (int64_t) (elastic + g) : 0);
    if (!p.cache.open_sized(std::vector<int64_t>((size_t) slots, (int64_t) p.blob_bytes), p.n_layers, p.n_expert, err)) {
        err = "mistral5: the VRAM expert tier: " + err;
        return false;
    }
    {   // the slots left once all of `elastic` is given up
        const int64_t keep = (int64_t) ((whole - std::min(whole, elastic)) / g * g);
        p.least = !p.cache.segmented() || keep >= p.cache.mapped_bytes() ? slots : p.live(p.cache.slots_after_shrink(keep), keep);
    }
    p.res.assign((size_t) p.n_layers * p.n_expert, -1);
    p.lend_from = slots >= p.n_expert ? slots - p.n_expert : -1;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Fill> list;
    if (!p.profile.empty()) {
        for (const auto& [l, e] : p.profile) {
            if ((int64_t) list.size() >= slots) break;
            if (l >= p.live_layers) continue;   // the MTP layer without the drafter
            const int32_t s = p.cache.admit(l, e);
            if (s == core::kNotResident) break;
            list.push_back({l, e, s});
        }
    } else {
        p.cache.set_per_layer_admission(true);   // the first routed of each layer take its share
    }
    if (!p.fill(list) || cudaEventSynchronize(p.fill_ev) != cudaSuccess) {
        err = "mistral5: filling the VRAM expert tier failed";
        return false;
    }
    for (const Fill& f : list) p.res[(size_t) f.layer * p.n_expert + f.expert] = f.slot;
    if (!list.empty() && !p.cache.verify_slot(list[0].slot, p.src.blob(list[0].layer, list[0].expert), err, (int64_t) p.blob_bytes)) {
        err = "mistral5: the VRAM tier's first slot: " + err;
        return false;
    }
    p.cache.note_filled((int64_t) list.size());
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) return false;
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // --resident-budget-gib: the hottest experts the card does not hold, by the profile, copied into page-locked RAM
    // (core::ResidentCopy); the source serves them from there, the rest from the pack
    if (p.ram_budget > 0 && !list.empty()) {
        const auto r0 = std::chrono::steady_clock::now();
        std::string e;
        if (p.src.ram().pin_cache_complement(p.cache, e, true, {}, -1, platform::ram_reserve(), p.ram_budget, &p.profile))
            basalt::log::info("basalt mistral5", "RAM expert tier: %.2f GiB of experts in page-locked RAM (%.1f%%), read in "
                              "%.1f s", (double) p.src.ram().resident_bytes() / 1073741824.0,
                              100.0 * (double) p.src.ram().resident_bytes() / (double) p.src.expert_bytes(),
                              std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count());
        else
            basalt::log::warn("basalt mistral5", "no RAM expert tier (%s): the rest are read from the pack", e.c_str());
    } else if (p.ram_budget > 0) {
        basalt::log::warn("basalt mistral5", "--resident-budget-gib needs an expert profile (--expert-profile or "
                          "--expert-profile-save's file): no RAM expert tier");
    }
    // The staged share's tables, once the RAM copy is in (its slots were reserved above): a window stages only
    // experts the copy holds mapped (device_alias), read again in begin_window when the copy's places move.
    if (p.stage_buf != nullptr) {
        const size_t le = (size_t) p.n_layers * p.n_expert;
        int st_least = 0, st_greatest = 0;
        bool ok = p.src.pcie_layer(0) &&
                  cudaMalloc((void**) &p.d_stage_src, le * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemset(p.d_stage_src, 0, le * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMallocHost((void**) &p.h_stage_src, le * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMalloc((void**) &p.d_eff, le * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMalloc((void**) &p.d_stage_k, p.stage_k_host.size() * sizeof(int32_t)) == cudaSuccess &&
                  cudaMemcpy(p.d_stage_k, p.stage_k_host.data(), p.stage_k_host.size() * sizeof(int32_t),
                             cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMalloc((void**) &p.d_stage_k0, p.stage_k_host.size() * sizeof(int32_t)) == cudaSuccess &&
                  cudaMemset(p.d_stage_k0, 0, p.stage_k_host.size() * sizeof(int32_t)) == cudaSuccess &&
                  cudaMalloc((void**) &p.d_kind, (size_t) kMoePairs * sizeof(int32_t)) == cudaSuccess &&
                  cudaDeviceGetStreamPriorityRange(&st_least, &st_greatest) == cudaSuccess &&
                  cudaStreamCreateWithPriority(&p.stage_st, cudaStreamNonBlocking, st_greatest) == cudaSuccess &&
                  cudaEventCreateWithFlags(&p.st_fork, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&p.st_join, cudaEventDisableTiming) == cudaSuccess;
        if (ok) {
            std::memset(p.h_stage_src, 0, le * sizeof(unsigned long long));
            p.stage_slots = alloc_stage;
            p.stage_gen = ~0ull;   // read at the first window
            basalt::log::info("basalt mistral5", "staged PCIe share: a window's last distinct RAM misses (at most "
                              "%d a layer) are copied into staging and computed on the card", alloc_stage);
        } else {
            cudaGetLastError();
            basalt::log::warn("basalt mistral5", "no staged PCIe share (the RAM copy is not mapped for the card)");
            if (p.d_stage_src) cudaFree(p.d_stage_src), p.d_stage_src = nullptr;
            if (p.h_stage_src) cudaFreeHost(p.h_stage_src), p.h_stage_src = nullptr;
            if (p.d_eff) cudaFree(p.d_eff), p.d_eff = nullptr;
            if (p.d_stage_k) cudaFree(p.d_stage_k), p.d_stage_k = nullptr;
            if (p.d_stage_k0) cudaFree(p.d_stage_k0), p.d_stage_k0 = nullptr;
            if (p.d_kind) cudaFree(p.d_kind), p.d_kind = nullptr;
            if (p.stage_st) cudaStreamDestroy(p.stage_st), p.stage_st = nullptr;
            if (p.st_fork) cudaEventDestroy(p.st_fork), p.st_fork = nullptr;
            if (p.st_join) cudaEventDestroy(p.st_join), p.st_join = nullptr;
            cudaFree(p.stage_buf), p.stage_buf = nullptr;
            p.stage_slots = 0;
        }
    }
    basalt::log::info("basalt mistral5", "VRAM expert tier: %lld slots (%.2f GiB, %.1f%% of the experts), %s; the last %d "
                      "lent to long prompts; %lld slots at the whole context", (long long) slots, (double) slots * stride / 1073741824.0,
                      100.0 * slots / ((double) p.live_layers * p.n_expert),
                      list.empty() ? "filled as the windows route (no profile)"
                                   : ("filled from the profile in " + std::to_string((int) (s * 1000)) + " ms").c_str(),
                      p.lend_from >= 0 ? p.n_expert : 0, (long long) p.least);
    return true;
}

std::vector<unsigned long long> Experts::lend(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    std::vector<unsigned long long> out;
    if (p.lend_from < 0 || !p.land(err)) return out;
    for (size_t i = 0; i < p.res.size(); ++i)
        if (p.res[i] >= p.lend_from) {
            p.lent.push_back({(int32_t) (i / p.n_expert), (int32_t) (i % p.n_expert), p.res[i]});
            p.res[i] = -1;
        }
    if (!p.place(stream, err)) return out;
    for (int s = 0; s < p.n_expert; ++s) out.push_back((unsigned long long) p.cache.device_slot((int32_t) (p.lend_from + s)));
    return out;
}

bool Experts::give_back(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (p.lent.empty()) return true;
    cudaEvent_t through = nullptr;   // the loan's last reads are done before the slots are written
    if (cudaEventCreateWithFlags(&through, cudaEventDisableTiming) != cudaSuccess) return false;
    cudaEventRecord(through, stream);
    cudaStreamWaitEvent(p.fill_st, through, 0);
    cudaEventDestroy(through);
    const auto t0 = std::chrono::steady_clock::now();
    if (!p.fill(p.lent) || cudaEventSynchronize(p.fill_ev) != cudaSuccess) {
        err = "mistral5: reading the lent experts back failed";
        return false;
    }
    for (const Fill& f : p.lent) p.res[(size_t) f.layer * p.n_expert + f.expert] = f.slot;
    basalt::log::info("basalt mistral5", "the prompt's loan: %zu experts read back in %.0f ms", p.lent.size(),
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    p.lent.clear();
    return p.place(stream, err);
}

void Experts::save_profile(const char* why) {
    Impl& p = *impl_;
    if (p.profile_save.empty() || p.save_foreign) return;
    std::vector<uint8_t> resident(p.heat.size(), 0);
    for (size_t i = 0; i < p.res.size(); ++i) resident[i] = p.res[i] >= 0;
    for (const std::vector<Fill>* out : {&p.lent, &p.away})   // (slots of the tier's all the same)
        for (const Fill& f : *out) resident[(size_t) f.layer * p.n_expert + f.expert] = 1;
    std::string e;
    const auto ranked = core::rank_learned_profile(p.n_layers, p.n_expert, resident, p.heat, p.profile);
    if (core::write_expert_profile(p.profile_save, p.n_layers, p.n_expert, ranked, e))
        basalt::log::info("basalt mistral5", "expert profile saved to %s (%s)", p.profile_save.c_str(), why);
    else
        basalt::log::warn("basalt mistral5", "the expert profile was not saved: %s", e.c_str());
}

bool Experts::off_card() const { return impl_->off; }
const unsigned long long* Experts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

bool Experts::staged() const { return impl_->stage_on(); }
uint64_t Experts::stage_bytes() const {
    return (uint64_t) impl_->stage_slots_want * (uint64_t) impl_->stage_stride;
}
const unsigned long long* Experts::live_tab(int l) const {
    Impl& p = *impl_;
    return p.stage_on() ? p.d_eff + (size_t) l * p.n_expert : tab(l);
}

const int32_t* Experts::stage_kind() const { return impl_->d_kind; }

void Experts::stage_plan(int l, const int32_t* ids, int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    // One-row windows stage nothing: a layer's pool time there is its slowest job's latency, so removing jobs
    // does not shorten it, and the copy (exposed past the mixer) only adds time. The plan still runs with the
    // zero choice, so the live table is tab and the ring/pool see exactly the pre-share split. Multi-row
    // windows (a prompt read in windows, a draft chain) are throughput-bound and stage by the cost table.
    const int32_t* ktab = rows > 1 ? p.d_stage_k : p.d_stage_k0;
    moe_stage_plan(ids, rows, p.k, p.n_expert, tab(l), p.d_stage_src + (size_t) l * p.n_expert, ktab,
                   p.d_eff + (size_t) l * p.n_expert, p.stage_buf, p.stage_stride, p.d_kind, stream);
}

void Experts::stage_copy(int l, const int32_t* ids, int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (rows <= 1) {   // nothing staged (stage_plan's zero choice): the join is already satisfied
        cudaEventRecord(p.st_join, p.stage_st);
        return;
    }
    cudaEventRecord(p.st_fork, stream);                    // the router has landed (the ids the split reads)
    cudaStreamWaitEvent(p.stage_st, p.st_fork, 0);
    moe_stage_copy(ids, rows, p.k, p.n_expert, tab(l), p.d_stage_src + (size_t) l * p.n_expert, p.d_stage_k,
                   p.stage_buf, p.stage_stride, (int64_t) p.blob_bytes, 8, p.stage_st);
    cudaEventRecord(p.st_join, p.stage_st);
}

void Experts::stage_join(cudaStream_t stream) {
    cudaStreamWaitEvent(stream, impl_->st_join, 0);
}

bool Experts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.wake();
    if (!p.stage_places(stream, err)) return false;
    return p.learn(stream, err);
}

void Experts::ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, live_tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream);
}

void Experts::log(int l, int at, int rows, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) l * kMoePairs + (size_t) at * p.k, ids,
                                               (size_t) rows * p.k * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
}

void Experts::merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, live_tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void Experts::end_window(int rows, int drafts, cudaStream_t stream) {
    Impl& p = *impl_;
    p.log_rows = rows;
    p.log_drafts = p.live_layers > p.fwd_layers ? drafts : 0;
    cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.live_layers * kMoePairs * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream);
    if (ce == cudaSuccess) ce = cudaEventRecord(p.log_ev, stream);
    if (ce != cudaSuccess) {
        p.log_rows = p.log_drafts = 0;
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    }
}

bool Experts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

int64_t Experts::lookups() const { return card_pairs() + cpu_pairs() + stage_pairs(); }
int64_t Experts::card_pairs() const { return impl_->card_pairs; }

Experts::Clock Experts::clock() const {
    const Impl& p = *impl_;
    Clock c;
    c.read_ms = (double) p.read_ns.load() / 1e6;
    c.pool_ms = (double) p.pool_ns.load() / 1e6;
    c.visits = p.visits.load();
    c.fault_visits = p.fault_visits.load();
    c.fault_ms = (double) p.fault_ns.load() / 1e6;
    c.clean_ms = (double) p.clean_ns.load() / 1e6;
    c.fault_pairs = p.fault_pairs.load();
    c.clean_pairs = p.clean_pairs.load();
    c.faults = p.faults.load();
    c.file_mb = (double) p.src.file_read_bytes() / 1e6;
    c.file_blobs = p.src.file_reads();
    c.ram_blobs = p.src.ram_reads();
    return c;
}
int64_t Experts::cpu_pairs() const { return impl_->cpu_pairs.load(std::memory_order_relaxed); }
int64_t Experts::stage_pairs() const { return impl_->staged_pairs.load(std::memory_order_relaxed); }
cpu::ExpertPool* Experts::pool() const { return impl_->pool.get(); }
core::FileExpertSource& Experts::source() { return impl_->src; }

}  // namespace basalt::models::mistral5
