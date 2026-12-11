// src/models/qwen4exp/decode/expert_dispatch.cpp - the pool's side of a layer: which routed experts go where.
#include "basalt/core/expert_source.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include <immintrin.h>

namespace basalt::core {

namespace {
// one router row (int8, a scale per 32 values) on an activation quantized the same way, as int16
BASALT_TARGET_AVX2_FMA_F16C float ahead_dot(const int8_t* w, const float* ws, const int16_t* x, const float* xs, int nb) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i q = _mm256_loadu_si256((const __m256i*) (w + b * 32));
        const __m256i w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)), w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q, 1));
        const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(w0, _mm256_loadu_si256((const __m256i*) (x + b * 32))),
                                           _mm256_madd_epi16(w1, _mm256_loadu_si256((const __m256i*) (x + b * 32 + 16))));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(ws[b] * xs[b]), acc);
    }
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

// Layer l's router on the previous layer's FFN input: each token's top experts, weighted by their softmax over them,
// summed per expert no GPU holds; the likeliest are read ahead.
void read_ahead_layer(const AheadRouter& R, ExpertSource* src, const int32_t* host_res, PeerExperts* peer, int64_t l,
                      const float* x_f, int64_t n_tok) {
    if (l >= R.n_layers || R.n_expert > 512 || R.top < 1) return;
    const int N = R.n_embd, NE = R.n_expert, NB = N / 32, top_n = std::min(R.top, 32);
    thread_local std::vector<int16_t> xq;
    thread_local std::vector<float> xs;
    xq.resize((size_t) N);
    xs.resize((size_t) NB);
    float score[512] = {};
    const int8_t* Q = R.q.data() + (size_t) l * NE * N;
    const float* S = R.s.data() + (size_t) l * NE * NB;
    for (int64_t t = 0; t < n_tok; ++t) {
        const float* x = x_f + (size_t) t * N;
        for (int b = 0; b < NB; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
            const float sc = amax / 127.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            xs[(size_t) b] = sc;
            for (int i = 0; i < 32; ++i) xq[(size_t) (b * 32 + i)] = (int16_t) std::lrintf(x[b * 32 + i] * inv);
        }
        int top[32];
        float val[32];
        int m = 0;
        for (int e = 0; e < NE; ++e) {
            const float v = ahead_dot(Q + (size_t) e * N, S + (size_t) e * NB, xq.data(), xs.data(), NB);
            if (m == top_n && v <= val[top_n - 1]) continue;
            int j = m < top_n ? m++ : top_n - 1;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; top[j] = top[j - 1]; --j; }
            val[j] = v;
            top[j] = e;
        }
        float sum = 0.0f, w[32];
        for (int j = 0; j < m; ++j) sum += (w[j] = std::exp(val[j] - val[0]));
        for (int j = 0; j < m; ++j) {
            const int e = top[j];
            if (host_res != nullptr && host_res[(size_t) l * (size_t) NE + (size_t) e] >= 0) continue;   // VRAM
            if (peer != nullptr && peer->has(l, e)) continue;
            score[e] += w[j] / sum;
        }
    }
    int32_t pick[32];
    int np = 0;
    const int most = std::min(R.most, 32);
    for (int e = 0; e < NE; ++e) {
        if (score[e] <= 0.0f) continue;
        if (np == most && score[e] <= score[pick[most - 1]]) continue;
        int j = np < most ? np++ : most - 1;
        while (j > 0 && score[pick[j - 1]] < score[e]) { pick[j] = pick[j - 1]; --j; }
        pick[j] = e;
    }
    if (np > 0) src->read_ahead(l, pick, np);
}
}  // namespace

// The predictor's thread: a layer's dispatch posts its FFN input at once and goes on; the next layers' likeliest
// experts are read ahead while this layer computes.  A post while the last job still runs is dropped.
struct AheadWorker {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool pending = false, quit = false;
    std::shared_ptr<const AheadRouter> R;
    ExpertSource* src = nullptr;
    const int32_t* host_res = nullptr;
    PeerExperts* peer = nullptr;
    int64_t layer = 0, n_tok = 0;
    std::vector<float> x;
    AheadWorker() { th = std::thread([this] { run(); }); }
    ~AheadWorker() {
        {
            std::lock_guard<std::mutex> g(mu);
            quit = true;
        }
        cv.notify_all();
        th.join();
    }
    void post(const ExpertDispatch& d, int64_t l, const float* x_f, int64_t nt) {
        {
            std::lock_guard<std::mutex> g(mu);
            if (pending) return;
            R = d.ahead;
            src = d.src;
            host_res = d.host_res;
            peer = d.peer;
            layer = l;
            n_tok = nt;
            x.assign(x_f, x_f + (size_t) nt * (size_t) R->n_embd);
            pending = true;
        }
        cv.notify_one();
    }
    void run() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return quit || pending; });
            if (quit) return;
            lk.unlock();
            for (int64_t t = layer; t < layer + R->lead && t < R->n_layers; ++t)   // the nearest layer's reads queue first
                read_ahead_layer(*R, src, host_res, peer, t, x.data(), n_tok);
            lk.lock();
            pending = false;
        }
    }
};

// ================================ THE ADAPTER ================================

// Read-ahead for what the CPU tier may read from the file: every routed id that no GPU holds.
static void advise_routed(ExpertDispatch& d, const int32_t* ids, int64_t n) {
    int32_t want[128];
    int64_t m = 0;
    for (int64_t i = 0; i < n && m < 128; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= d.n_expert) continue;
        if (d.host_res != nullptr && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;
        if (d.peer != nullptr && d.peer->has(d.layers, e)) continue;
        bool seen = false;
        for (int64_t j = 0; j < m && !seen; ++j) seen = want[j] == e;
        if (!seen) want[m++] = e;
    }
    if (m > 0) d.src->advise_cpu(d.layers, want, m);
}

void expert_pool_dispatch(void* user, const float*, const int32_t*, const float*, int64_t n_embd, int64_t, float*) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    // Clause 3: a mismatched width does not produce a wrong answer - it produces a walk off the end of a row into the
    // next one's values, which is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != basalt::models::qwen4exp::active_shape().embd) {
        d.failed = true;
        d.fail = "the activation is not the model's width";
        d.fail_layer = d.layers;
        return;
    }
    // a native pack runs its experts in verify windows only (the driver guarantees it)
    d.failed = true;
    d.fail = "the single-token expert path does not take a native (IQ) pack";
    d.fail_layer = d.layers;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
// are fixed arrays of this many entries: MAXT tokens of the model's 10 routed experts must fit, and a larger k is
// refused at run time rather than written past them.
constexpr int64_t kMaxWindowEntries = 128;
static_assert(basalt::kernels::cpu::MAXT * 10 <= kMaxWindowEntries, "a verify window's entries overflow the tables");
}  // namespace

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out) {
    using namespace basalt::kernels::cpu;
    // the rows' width: the active shape's (geometry.hpp's H is Flash-Next's Q2 blob only)
    const int64_t H = basalt::models::qwen4exp::active_shape().embd;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > MAXT) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        d.fail_layer = d.layers;
        return;
    }
    if (k < 1 || n_tok * k > kMaxWindowEntries) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) MAXT);
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    if (native && d.nact_multi.size() < (size_t) MAXT * kNativeActBytes) d.nact_multi.resize((size_t) MAXT * kNativeActBytes);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (MAXT * k));
    const auto c0 = std::chrono::steady_clock::now();
    if (!d.ram_heat.empty())   // the RAM copy's re-rank (QfnRuntime::rerank_ram)
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.ram_heat[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    if (!d.usage.empty())
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    // ---- the GPU's share, decided and published FIRST so the GPU starts while the CPU works.  Distinct experts in
    // routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    const int64_t n = n_tok * k;
    if (d.ahead != nullptr && d.layers + 1 < d.ahead->n_layers) {
        if (!d.ahead_worker) d.ahead_worker = std::make_shared<AheadWorker>();
        d.ahead_worker->post(d, d.layers + 1, x_f, n_tok);
    }
    if (n <= kMaxWindowEntries) advise_routed(d, ids, n);
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe
    // the device planned the layer; only its CPU entries are the pool's
    const bool ext = d.plan != nullptr && d.plan->ext_kind != nullptr && n <= kMaxWindowEntries;
    if (ext) {
        for (int64_t i = 0; i < n; ++i) kind[i] = d.plan->ext_kind[i];
    } else if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        int64_t distinct[kMaxWindowEntries], first_of[kMaxWindowEntries];
        int nd = 0, nmiss = 0;
        for (int64_t i = 0; i < n; ++i) {
            first_of[i] = i;
            for (int64_t j = 0; j < i; ++j)
                if (ids[j] == ids[i]) { first_of[i] = first_of[j]; break; }
            if (first_of[i] == i) {
                distinct[nd++] = i;
                const int32_t e = ids[i];
                if (e >= 0 && e < d.n_expert && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0 &&
                    !(d.peer != nullptr && d.peer->has(d.layers, e))) ++nmiss;
            }
        }
        const bool pcie_ok = d.pcie_num > 0 && d.src->pcie_layer(d.layers);
        const int m = pcie_ok ? (nmiss * d.pcie_num) >> 8 : 0;
        int miss_rank = 0, groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        int64_t pcie_i0[64];
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (e >= 0 && e < d.n_expert) {
                const int32_t slot = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                    kd = 2;                        // multi-GPU: the second GPU computes it
                } else {
                    if (miss_rank >= nmiss - m && fetches < P.staging_cap && fetches < 64) {
                        const uint8_t* src = d.src->pinned(d.layers, e) ? d.src->blob(d.layers, e) : nullptr;
                        if (src != nullptr) {
                            kd = 1;
                            pcie_i0[fetches] = i0;
                            ++fetches;
                        }
                    }
                    ++miss_rank;
                }
            }
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) kind[i] = kd;
            if (kd != 0) continue;                 // the VRAM groups first; the PCIe groups below
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++groups;
        }
        P.start[groups] = entries;
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: the arena alias, entries after the VRAM ones
            const int64_t i0 = pcie_i0[q];
            P.ptr2[q] = (unsigned long long) d.src->device_alias(d.layers, ids[i0]);
            P.start2[q] = entries;
            for (int64_t i = i0; i < n; ++i)
                if (first_of[i] == i0) {
                    P.dst[entries] = (int32_t) i;
                    P.tok[entries] = (int32_t) (i / k);
                    ++entries;
                }
            ++d.pcie_experts;
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (P.publish) P.publish(P.ctx);
        if (P.staged) P.staged(P.ctx);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
    if (d.peer != nullptr && !ext) {         // multi-GPU: start the second GPU's share before the CPU's own work
        std::string perr;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, out)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself
    const bool gpu_zeroes_hits = (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap);
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i)
        if (kind[i] < 0) { any_cpu = true; break; }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        // a token whose experts all run on a GPU (CUDA0 or the peer) needs no CPU activation
        for (int64_t t = 0; t < n_tok; ++t) {
            bool cpu = false;   // an id of -1 (dropped by the route tail skip) needs no activation
            for (int64_t j = t * k; j < (t + 1) * k; ++j) cpu |= kind[j] < 0 && ids[j] >= 0;
            if (!cpu) continue;
            if (native && basalt::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * H, d.nact_multi.data() + (size_t) t * kNativeActBytes);
            else
                act_quant_q8_1(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    // the CPU's distinct experts in job order, their blobs produced together: a file-backed source reads them side
    // by side while the pool computes the ones held in RAM
    int32_t cpu_e[kMaxWindowEntries];
    const uint8_t* cpu_b[kMaxWindowEntries];
    bool cpu_pend[kMaxWindowEntries];
    int ncpu = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (kind[i] >= 0 || e < 0 || e >= d.n_expert || d.job_of[(size_t) e] >= 0) continue;
        d.job_of[(size_t) e] = (int16_t) ncpu;
        cpu_e[ncpu++] = e;
    }
    // --route-skip-uncached: an expert the files would have to produce, light in every entry of the window, is dropped
    // before its read starts (its entries' rows are zeros below)
    int32_t skip_e[kMaxWindowEntries];
    int nskip = 0;
    if (d.skip_uncached > 0.0f && ext && d.plan->ext_w != nullptr && ncpu > 0) {
        int keep = 0;
        for (int q = 0; q < ncpu; ++q) {
            const int32_t e = cpu_e[q];
            float wmax = 0.0f;
            for (int64_t i = 0; i < n; ++i)
                if (ids[i] == e && kind[i] < 0) wmax = std::max(wmax, d.plan->ext_w[i]);
            if (wmax < d.skip_uncached && !d.src->in_ram(d.layers, e)) {
                skip_e[nskip++] = e;
                d.job_of[(size_t) e] = -1;
                continue;
            }
            d.job_of[(size_t) e] = (int16_t) keep;
            cpu_e[keep++] = e;
        }
        ncpu = keep;
    }
    const auto skipped_expert = [&](int64_t e) {
        for (int q = 0; q < nskip; ++q)
            if (skip_e[q] == e) return true;
        return false;
    };
    if (ncpu > 0) {
        d.src->layer_blobs_start(d.layers, cpu_e, ncpu, cpu_b, cpu_pend);
        int nfill = 0;
        for (int q = 0; q < ncpu; ++q) nfill += cpu_pend[q] ? 1 : 0;
        if (nfill > 0) {
            d.n_fills += nfill;
            d.fill_mb += (double) nfill * (double) basalt::kernels::cpu::expert_layout().blob_bytes(d.layers) / 1e6;
        }
    }
    for (int q = 0; q < ncpu; ++q) d.job_of[(size_t) cpu_e[q]] = -1;
    int njobs = 0;
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * H;
            if (e < 0 && ext) {             // dropped by the route tail skip: no work, no contribution
                std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                d.fail = "a routed expert id is out of range";
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            d.map.note((int) d.layers, (int) e);
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a peer result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;   // PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU;
                // ext: the GPU reads only the CPU rows
                if (!(ext || (kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            if (nskip > 0 && skipped_expert(e)) {   // --route-skip-uncached: not read, no contribution
                std::memset(row, 0, (size_t) H * sizeof(float));
                ++d.skipped;
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo < 0) {
                const uint8_t* b = njobs < ncpu && cpu_e[njobs] == e ? cpu_b[njobs] : nullptr;
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi.data() + (size_t) t * kNativeActBytes : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    const auto c3 = std::chrono::steady_clock::now();
    if (njobs > 0) {
        // the jobs whose blobs are in memory first, started while the reads run; then the read ones, each run with
        // those read after it already (every job's rows are its own: the order and the batches change no bits)
        const NativeFmt& f = lay.fmt[(size_t) d.layers];
        if (d.jobs_run.size() < (size_t) njobs) d.jobs_run.resize(d.jobs_multi.size());
        int q_of[kMaxWindowEntries], nr = 0;
        for (int q = 0; q < njobs; ++q)
            if (!cpu_pend[q]) d.jobs_run[(size_t) nr] = d.jobs_multi[(size_t) q], q_of[nr++] = q;
        const int ready = nr;
        for (int q = 0; q < njobs; ++q)
            if (cpu_pend[q]) d.jobs_run[(size_t) nr] = d.jobs_multi[(size_t) q], q_of[nr++] = q;
        const auto nw = [] { return std::chrono::steady_clock::now(); };
        const auto el = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        if (ready == njobs) {
            const auto p0 = nw();
            d.pool->run_split_multi_native(f, d.jobs_run.data(), njobs);
            d.ms_poolrun += el(p0, nw());
        } else {
            if (ready > 0) d.pool->start_split_multi_native(f, d.jobs_run.data(), ready);
            for (int at = ready; at < njobs;) {
                if (!d.src->blob_ready(q_of[at])) ++d.n_waited;
                const auto w0 = nw();
                d.src->blob_wait(q_of[at]);
                const auto w1 = nw();
                d.ms_readwait += el(w0, w1);
                ++d.n_waits;
                int end = at + 1;
                while (end < njobs && d.src->blob_ready(q_of[end])) ++end;
                const auto p0 = nw();
                if (at == ready && ready > 0) d.pool->finish_split_multi_native();
                d.pool->run_split_multi_native(f, d.jobs_run.data() + at, end - at);
                d.ms_poolrun += el(p0, nw());
                at = end;
            }
        }
    }
    if (d.peer != nullptr && !ext) {         // multi-GPU: the second GPU's rows, into the same mapped rows
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    for (int64_t i = 0; i < n_tok * k; ++i) {
        const int64_t e = ids[i];
        if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
    }
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(d.layers))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, which differs by up to 2^-11 relative per chunk.  `quantize_q8_0_scaled` adopts
        // the CPU's rule and scale, and the kernel takes the fp32 array.  Falling back to fp16 `d` would
        // reintroduce the divergence, so the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales";
            return;
        }
        basalt::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, basalt::models::qwen4exp::active_shape().embd,
                                              cs);
        basalt::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) {
            cudaEventRecord((cudaEvent_t) d.hit_done, cs);
            // ONE driver entry here: if the work was waiting for the host to enter the driver, this is what lets it
            // start while the pool runs.
            (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        }
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    basalt::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA ================================

}  // namespace basalt::core
