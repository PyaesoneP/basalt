// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (basalt/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/doorbell.cuh"

#include <cuda_runtime.h>

#include <algorithm>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__global__ void __launch_bounds__(kThreads) embed_streams_kernel(const uint16_t* table, const int32_t* __restrict__ tokens,
                                                                  int width, int copies, float* __restrict__ out) {
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * copies * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = __uint_as_float((uint32_t) row[i] << 16);
        for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void __launch_bounds__(kThreads) replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = x[(size_t) r * width + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void __launch_bounds__(kThreads) read_norm_kernel(const float* __restrict__ streams, const float* __restrict__ logit,
                                                              const float* __restrict__ w, float eps, int width,
                                                              float* __restrict__ out) {
    const int r = blockIdx.x;
    float f[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) f[s] = sigmoidf(logit[s]);
    const float* x = streams + (size_t) r * kStreams * width;
    float* o = out + (size_t) r * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float v = 0.f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) v += f[s] * x[(size_t) s * width + i];
        o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) o[i] = o[i] * inv * w[i];
}

__global__ void __launch_bounds__(kThreads) write_kernel(float* __restrict__ streams, const float* __restrict__ update,
                                                          const float* __restrict__ wl, const float* __restrict__ rl,
                                                          float max_forget, int width) {
    const int r = blockIdx.x;
    float wr[kStreams], ret[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wr[s] = 2.0f * sigmoidf(wl[s]);
        ret[s] = 1.0f - max_forget * sigmoidf(-rl[s]);
    }
    float* x = streams + (size_t) r * kStreams * width;
    const float* u = update + (size_t) r * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = u[i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) x[(size_t) s * width + i] = x[(size_t) s * width + i] * ret[s] + v * wr[s];
    }
}

__global__ void relu2_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
        y[i] = v * v;
    }
}

__device__ __forceinline__ float bf16_rn(float v) {   // round to the nearest BF16, ties to even (NaN kept quiet)
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return __uint_as_float(u | 0x00400000u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

__global__ void relu2_dense_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(cap * tanhf(bf16_rn(x[i]) / cap), 0.0f);
        y[i] = bf16_rn(v * v);
    }
}

__global__ void relu2_routed_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(bf16_rn(cap * tanhf(x[i] / cap)), 0.0f);
        y[i] = v * v;
    }
}

__global__ void round_bf16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = bf16_rn(x[i]);
}

__global__ void round_bf16_pack_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = (uint16_t) (__float_as_uint(bf16_rn(x[i])) >> 16);
}

__global__ void relu2_routed_range_kernel(float* __restrict__ x, int width, const int32_t* __restrict__ first,
                                          const int32_t* __restrict__ end, float cap) {
    const int64_t a = (int64_t) *first * width, n = (int64_t) (*end - *first) * width;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(bf16_rn(cap * tanhf(x[a + i] / cap)), 0.0f);
        x[a + i] = v * v;
    }
}

__global__ void clip_bounds_kernel(const int32_t* __restrict__ bounds, int n, int lo, int count, int32_t* __restrict__ out) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e <= n; e += gridDim.x * blockDim.x)
        out[e] = min(max(bounds[e] - lo, 0), count);
}

__global__ void mask_off_card_kernel(const int32_t* __restrict__ ids, int n, const unsigned long long* __restrict__ tab,
                                     int32_t* __restrict__ out) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
        const int32_t e = ids[p];
        out[p] = e >= 0 && tab[e] != 0 ? e : -1;
    }
}

__global__ void mask_staged_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ kind, int n,
                                   int32_t* __restrict__ out) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x)
        out[p] = kind[p] == 1 ? ids[p] : -1;
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void __launch_bounds__(kThreads) latent_combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, const float* __restrict__ norm,
                                                                   float eps, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float v = 0.f;
        for (int j = 0; j < k; ++j) v += w[(size_t) r * k + j] * e[((size_t) r * k + j) * width + i];
        o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) o[i] = o[i] * inv * norm[i];
}

__global__ void __launch_bounds__(kThreads) mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                                               const float* __restrict__ we, const float* __restrict__ wh,
                                                               float eps, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    const float* er = e + (size_t) r * width;
    const float* hr = h + (size_t) r * width;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    const float ie = 1.0f / sqrtf(block_sum(se) / (float) width + eps);
    const float ih = 1.0f / sqrtf(block_sum(sh) / (float) width + eps);
    float* o = out + (size_t) r * 2 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        o[i] = er[i] * ie * we[i];
        o[width + i] = hr[i] * ih * wh[i];
    }
}

// ---- the DeltaProduct

__global__ void gdp_conv_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                const float* __restrict__ state, int rows, int cols, int taps, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int t = r - (taps - 1) + j;   // the input j taps back
        const float x = t >= 0 ? proj[(size_t) t * ld + c] : state[(size_t) (taps - 1 + t) * cols + c];
        acc += w[(size_t) c * taps + j] * x;
    }
    out[(size_t) r * cols + c] = acc / (1.0f + expf(-acc));
}

// Thread per (channel, layer): the layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
__global__ void gdp_conv_commit_kernel(const float* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float* src = in + (size_t) blockIdx.y * in_stride;
    float* st = state + (size_t) blockIdx.y * state_stride;
    float keep[8];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? src[(size_t) t * ld + c] : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
}

// A row's DeltaProduct inputs made ready for the scan, in place: each head's q and each step's k L2-normed (a warp a
// vector, 4 values a lane, the reduction order the scan's own norms had), the decay input to the decay and the step
// inputs to their betas.
constexpr int kPrepThreads = 256;
__global__ void __launch_bounds__(kPrepThreads) gdp_prep_kernel(float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab,
                                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                int heads, int n) {
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qc = heads * kGdpK, kc = heads * n * kGdpK, cols = qc + kc + heads * n * kGdpV;
    float* cr = conv + (size_t) r * cols;
    for (int vec = warp; vec < heads * (1 + n); vec += kPrepThreads / 32) {   // q of each head, then k of each (head, step)
        float* x = cr + (size_t) vec * kGdpK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            ss += v[i] * v[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane + 32 * i] = v[i] * inv;
    }
    float* abr = ab + (size_t) r * ld_ab;
    for (int i = threadIdx.x; i < heads * (1 + n); i += kPrepThreads) {
        const float x = abr[i];
        abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
    }
}

// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

// A warp per (head, value row): the row of the state in registers (4 values a lane), the rows of the call in order, the
// next row's inputs loaded while this one runs.
constexpr int kScanWarps = 8;
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                   float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kScanWarps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int cols = heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cols, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        if (r + 1 < rows) cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane + 32 * i] = s[i];
}

// A warp per (row, head): kGdpV values, 2 a lane.
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    float* yr = y + ((size_t) r * heads + h) * kGdpV;
#pragma unroll
    for (int i = 0; i < 2; ++i) yr[lane + 32 * i] = t[i] * inv * w[h * kGdpV + lane + 32 * i];
}

// ---- the experts off the card

constexpr int kRingThreads = 256;

__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ x, int width, int layer, float* x_m,
                                                                int32_t* ids_m, MoeBell* bell, uint32_t* seq) {
    namespace bk = basalt::kernels;
    __shared__ uint32_t off_rows, stopped;
    const int n = rows * k;
    if (threadIdx.x == 0) off_rows = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e]) atomicOr(&off_rows, 1u << (i / k));
    }
    __syncthreads();
    const uint32_t m = off_rows;
    if (!m) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) ids_m[i] = ids[i];
    for (int r = 0; r < rows; ++r)
        if (m >> r & 1)
            for (int c = threadIdx.x; c < width; c += kRingThreads) x_m[(size_t) r * width + c] = x[(size_t) r * width + c];
    if (threadIdx.x == 0) bk::doorbell_store_relaxed(&bell->ticket, ticket);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kRingThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                 const unsigned long long* __restrict__ tab,
                                                                 const float* host_rows, float* __restrict__ out, int width,
                                                                 MoeBell* bell, const uint32_t* seq) {
    namespace bk = basalt::kernels;
    const int p = blockIdx.x, e = ids[p];
    if (e < 0 || tab[e]) return;
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) taken = bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    float* o = out + (size_t) p * width;
    for (int c = threadIdx.x; c < width; c += kRingThreads) o[c] = __ldcv(host_rows + (size_t) p * width + c);
}

// The staged split (dm_stage_split of the fork's dec_moe.cuh, on this model's pairs): of the layer's distinct CPU
// misses (an entry of kind -1 that is its expert's first such entry), the last stage_k[m] in routing order whose
// blob has a host-RAM address and which no other entry of the same token shares go to kind 1 (every entry of
// theirs). q is kMoePairs words of block scratch; every thread calls it.
__device__ void moe_stage_split(const int32_t* s_ids, int32_t* s_kind, int n, int tid, int k_top, int n_expert,
                                const unsigned long long* stage_src, const int32_t* stage_k, int32_t* q) {
    if (stage_src == nullptr) return;
    const bool in = tid < n;
    const int32_t e = in ? s_ids[tid] : -1;
    const bool miss = in && s_kind[tid] < 0 && e >= 0 && e < n_expert;
    bool first = miss;
    for (int j = 0; first && j < tid; ++j)
        if (s_ids[j] == e && s_kind[j] < 0) first = false;
    q[tid] = first ? 1 : 0;
    __syncthreads();
    int m = 0;
    for (int j = 0; j < n; ++j) m += q[j];
    const int sel = stage_k[m];
    if (sel <= 0) {
        __syncthreads();
        return;
    }
    bool el = first && stage_src[e] != 0ull;
    for (int j = 0; el && j < n; ++j)   // a group holds one entry per token
        if (j != tid && s_ids[j] == e && j / k_top == tid / k_top) el = false;
    __syncthreads();
    q[tid] = el ? 1 : 0;
    __syncthreads();
    bool st = false;
    if (el) {
        int after = 0;
        for (int j = tid + 1; j < n; ++j) after += q[j];
        st = after < sel;
    }
    __syncthreads();
    q[tid] = st ? 1 : 0;
    __syncthreads();
    bool staged = false;
    for (int j = 0; miss && j < n; ++j)
        if (q[j] && s_ids[j] == e) staged = true;
    __syncthreads();
    if (staged) s_kind[tid] = 1;
    __syncthreads();
}

// Kind 1's groups in routing order (dm_group of the fork's dec_moe.cuh): s_first/s_cnt per entry, s_gidx/s_gstart
// per first entry, s_pos per entry, *s_ng the group count.
__device__ void moe_stage_group(const int32_t* s_ids, const int32_t* s_kind, int n, int tid, int32_t* s_first,
                                int32_t* s_cnt, int32_t* s_gstart, int32_t* s_gidx, int32_t* s_pos, int32_t* s_ng) {
    int first = tid, rank = 0, cnt = 0;
    const bool mine = tid < n && s_kind[tid] == 1;
    if (mine) {
        const int32_t e = s_ids[tid];
        for (int j = 0; j < n; ++j)
            if (s_ids[j] == e && s_kind[j] == 1) {
                if (j < first) first = j;
                if (j < tid) ++rank;
                ++cnt;
            }
    }
    s_first[tid] = mine && first == tid ? 1 : 0;
    s_cnt[tid] = mine && first == tid ? cnt : 0;
    __syncthreads();
    if (mine && first == tid) {
        int gi = 0, es = 0;
        for (int j = 0; j < tid; ++j) {
            gi += s_first[j];
            es += s_cnt[j];
        }
        s_gidx[tid] = gi;
        s_gstart[tid] = es;
    }
    __syncthreads();
    s_pos[tid] = mine ? s_gstart[first] + rank : -1;
    if (tid == 0) {
        int ng = 0;
        for (int j = 0; j < n; ++j) ng += s_first[j];
        *s_ng = ng;
    }
    __syncthreads();
}

// One block's derivation of the split (the plan kernel once, the copy kernel in every block): kinds from tab, the
// staged split, kind 1's groups in routing order and their sources in s_src; kind_out (the plan's only) also takes
// the kinds. Returns the staged group count (capped at the staging slots).
__device__ int moe_stage_derive(const int32_t* ids, int rows, int k, int n_expert,
                                const unsigned long long* __restrict__ tab, const unsigned long long* __restrict__ stage_src,
                                const int32_t* __restrict__ stage_k, int tid, int32_t* s_ids, int32_t* s_kind,
                                int32_t* s_first, int32_t* s_cnt, int32_t* s_gstart, int32_t* s_gidx, int32_t* s_pos,
                                int32_t* s_ng, unsigned long long* s_src, int32_t* kind_out) {
    const int n = rows * k;
    if (tid < n) s_ids[tid] = __ldcg(ids + tid);
    __syncthreads();
    if (tid < n) {
        const int32_t e = s_ids[tid];
        s_kind[tid] = e >= 0 && e < n_expert && tab[e] != 0 ? 0 : -1;
    }
    __syncthreads();
    moe_stage_split(s_ids, s_kind, n, tid, k, n_expert, stage_src, stage_k, s_first);
    moe_stage_group(s_ids, s_kind, n, tid, s_first, s_cnt, s_gstart, s_gidx, s_pos, s_ng);
    const int ng = min(*s_ng, kMoeStageMax);
    if (tid < n && s_first[tid] && s_gidx[tid] < kMoeStageMax) s_src[s_gidx[tid]] = stage_src[s_ids[tid]];
    __syncthreads();
    if (kind_out != nullptr && tid < n) kind_out[tid] = s_kind[tid];
    return ng;
}

// The plan (one block on the window's stream): eff is tab with the staged experts pointed at their staging slots,
// kind the pairs' tiers. The copies land on the side stream afterwards; the staged product waits for them.
__global__ void __launch_bounds__(kRingThreads) moe_stage_plan_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                      int n_expert,
                                                                      const unsigned long long* __restrict__ tab,
                                                                      const unsigned long long* __restrict__ stage_src,
                                                                      const int32_t* __restrict__ stage_k,
                                                                      unsigned long long* __restrict__ eff,
                                                                      const uint8_t* staging, int64_t stride,
                                                                      int32_t* kind_out) {
    __shared__ int32_t s_ids[kMoePairs], s_kind[kMoePairs], s_first[kMoePairs], s_cnt[kMoePairs], s_gstart[kMoePairs];
    __shared__ int32_t s_gidx[kMoePairs], s_pos[kMoePairs], s_ng;
    __shared__ unsigned long long s_src[kMoeStageMax];
    const int tid = threadIdx.x, n = rows * k;
    const int ng = moe_stage_derive(ids, rows, k, n_expert, tab, stage_src, stage_k, tid, s_ids, s_kind, s_first, s_cnt,
                                    s_gstart, s_gidx, s_pos, &s_ng, s_src, kind_out);
    for (int e = tid; e < n_expert; e += kRingThreads) eff[e] = tab[e];
    __syncthreads();   // the staged writes below must land after the copy that would zero them
    if (tid < n && s_first[tid] && s_gidx[tid] < ng) {
        const int g = s_gidx[tid];
        eff[s_ids[tid]] = (unsigned long long) (staging + (int64_t) g * stride) + (s_src[g] & 127ull);
    }
}

// The copy (every block on the side stream): its part of each staged blob from host RAM into its staging slot,
// whole 128-byte lines (slot q's blob at its source's offset in its first line).
constexpr int kStageUnroll = 4;
__global__ void __launch_bounds__(kRingThreads) moe_stage_copy_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                      int n_expert,
                                                                      const unsigned long long* __restrict__ tab,
                                                                      const unsigned long long* __restrict__ stage_src,
                                                                      const int32_t* __restrict__ stage_k,
                                                                      uint8_t* staging, int64_t stride,
                                                                      int64_t blob_bytes) {
    __shared__ int32_t s_ids[kMoePairs], s_kind[kMoePairs], s_first[kMoePairs], s_cnt[kMoePairs], s_gstart[kMoePairs];
    __shared__ int32_t s_gidx[kMoePairs], s_pos[kMoePairs], s_ng;
    __shared__ unsigned long long s_src[kMoeStageMax];
    const int tid = threadIdx.x;
    const int ng = moe_stage_derive(ids, rows, k, n_expert, tab, stage_src, stage_k, tid, s_ids, s_kind, s_first, s_cnt,
                                    s_gstart, s_gidx, s_pos, &s_ng, s_src, nullptr);
    const int64_t step = (int64_t) gridDim.x * kRingThreads;
    for (int g = 0; g < ng; ++g) {
        const unsigned long long src = s_src[g];
        const uint4* s = (const uint4*) (src & ~127ull);
        uint4* d = (uint4*) (staging + (int64_t) g * stride);
        const int64_t chunks = (int64_t) (((src + (unsigned long long) blob_bytes + 127ull) / 128ull - src / 128ull) * 8ull);
        int64_t i = (int64_t) blockIdx.x * kRingThreads + tid;
        for (; i + (kStageUnroll - 1) * step < chunks; i += kStageUnroll * step) {
            uint4 v[kStageUnroll];
#pragma unroll
            for (int u = 0; u < kStageUnroll; ++u) v[u] = __ldcv(s + i + u * step);
#pragma unroll
            for (int u = 0; u < kStageUnroll; ++u) d[i + u * step] = v[u];
        }
        for (; i < chunks; i += step) d[i] = __ldcv(s + i);
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, 1, out);
    check("embed_rows");
}

void replicate_streams(const float* x, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    replicate_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams");
}

void read_norm(const float* streams, const float* logit, const float* w, float eps, int rows, int width, float* out,
               void* stream) {
    if (rows <= 0) return;
    read_norm_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(streams, logit, w, eps, width, out);
    check("read_norm");
}

void write_streams(float* streams, const float* update, const float* write, const float* retain, float max_forget,
                   int rows, int width, void* stream) {
    if (rows <= 0) return;
    write_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(streams, update, write, retain, max_forget, width);
    check("write_streams");
}

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    relu2_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, y, n, cap);
    check("relu2");
}

void relu2_dense(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    relu2_dense_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, y, n, cap);
    check("relu2_dense");
}

void relu2_routed(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    relu2_routed_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, y, n, cap);
    check("relu2_routed");
}

void round_bf16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_bf16_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_bf16");
}

void round_bf16_pack(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_bf16_pack_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_bf16_pack");
}

void relu2_routed_range(float* x, int width, const int32_t* first, const int32_t* end, int64_t max_rows, float cap,
                        void* stream) {
    if (max_rows <= 0) return;
    relu2_routed_range_kernel<<<elems_grid(max_rows * width), 256, 0, (cudaStream_t) stream>>>(x, width, first, end, cap);
    check("relu2_routed_range");
}

void clip_bounds(const int32_t* bounds, int n, int lo, int count, int32_t* out, void* stream) {
    if (n < 0) return;
    clip_bounds_kernel<<<(unsigned) ((n + 256) / 256), 256, 0, (cudaStream_t) stream>>>(bounds, n, lo, count, out);
    check("clip_bounds");
}

void mask_off_card(const int32_t* ids, int n, const unsigned long long* tab, int32_t* out, void* stream) {
    if (n <= 0) return;
    mask_off_card_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ids, n, tab, out);
    check("mask_off_card");
}

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream) {
    if (rows <= 0) return;
    latent_combine_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, w, k, width, norm, eps, out);
    check("latent_combine");
}

void add(const float* a, const float* b, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    add_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(a, b, y, n);
    check("add");
}

void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream) {
    if (rows <= 0) return;
    mtp_concat_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, h, we, wh, eps, width, out);
    check("mtp_concat");
}

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kRows || rows * k > kMoePairs || layer < 0 || layer > 0xff)
        throw std::runtime_error("mistral5 moe_ring: rows, pairs or layer");
    moe_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, tab, x, width, layer, x_m, ids_m, bell, seq);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    moe_merge_kernel<<<(unsigned) (rows * k), kRingThreads, 0, (cudaStream_t) stream>>>(ids, tab, host_rows, out, width, bell,
                                                                                        seq);
    check("moe_merge");
}

void moe_stage_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* tab,
                    const unsigned long long* stage_src, const int32_t* stage_k, unsigned long long* eff,
                    const uint8_t* staging, int64_t stride, int32_t* kind, void* stream) {
    if (rows <= 0) return;
    if (rows > kRows || rows * k > kMoePairs || n_expert <= 0 || n_expert > 512)
        throw std::runtime_error("mistral5 moe_stage_plan: rows, pairs or experts");
    moe_stage_plan_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(
        ids, rows, k, n_expert, tab, stage_src, stage_k, eff, staging, stride, kind);
    check("moe_stage_plan");
}

void moe_stage_copy(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* tab,
                    const unsigned long long* stage_src, const int32_t* stage_k, uint8_t* staging, int64_t stride,
                    int64_t blob_bytes, int blocks, void* stream) {
    if (rows <= 0) return;
    if (rows > kRows || rows * k > kMoePairs || n_expert <= 0 || n_expert > 512)
        throw std::runtime_error("mistral5 moe_stage_copy: rows, pairs or experts");
    moe_stage_copy_kernel<<<(unsigned) std::max(blocks, 1), kRingThreads, 0, (cudaStream_t) stream>>>(
        ids, rows, k, n_expert, tab, stage_src, stage_k, staging, stride, blob_bytes);
    check("moe_stage_copy");
}

void mask_staged(const int32_t* ids, const int32_t* kind, int n, int32_t* out, void* stream) {
    if (n <= 0) return;
    mask_staged_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ids, kind, n, out);
    check("mask_staged");
}

void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv: 2 to 9 taps");
    const int cols = s.conv_cols();
    gdp_conv_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        proj, ld, w, state, rows, cols, s.conv, out);
    check("gdp_conv");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_commit: 2 to 9 taps");
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
}

void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream) {
    if (rows <= 0) return;
    gdp_prep_kernel<<<rows, kPrepThreads, 0, (cudaStream_t) stream>>>(conv, ab, ld_ab, a_log, dt_bias, s.heads, s.n);
    check("gdp_prep");
}

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps));
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: gdp_scan_kernel<1><<<grid, kScanWarps * 32, 0, st>>>(conv, ab, ld_ab, state, state_out, rows, s.heads, out); break;
    case 2: gdp_scan_kernel<2><<<grid, kScanWarps * 32, 0, st>>>(conv, ab, ld_ab, state, state_out, rows, s.heads, out); break;
    case 3: gdp_scan_kernel<3><<<grid, kScanWarps * 32, 0, st>>>(conv, ab, ld_ab, state, state_out, rows, s.heads, out); break;
    case 4: gdp_scan_kernel<4><<<grid, kScanWarps * 32, 0, st>>>(conv, ab, ld_ab, state, state_out, rows, s.heads, out); break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* stream) {
    if (rows <= 0) return;
    gdp_gate_norm_kernel<<<dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        x, gate, ld, w, eps, s.heads, y);
    check("gdp_gate_norm");
}

}  // namespace basalt::models::mistral5
