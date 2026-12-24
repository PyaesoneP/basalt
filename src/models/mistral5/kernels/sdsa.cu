// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The smallest power of two at least amax / 448 (0 for 0): the release's FP8 row scale.
__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

// A warp's 128 values (4 a lane, lane + 32 i) as E4M3 under a power-of-two scale; returns the scale.
__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// Position p's cache row: on the card below card_rows, in mapped RAM from there on.
template <class T>
__device__ __forceinline__ T* kv_row(T* card, T* host, int64_t card_rows, int64_t p, size_t row_bytes) {
    return p < card_rows ? card + (size_t) p * row_bytes : host + (size_t) (p - card_rows) * row_bytes;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, uint8_t* __restrict__ cache_h,
                                int64_t card_rows, int fmt) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = kv_row(cache, cache_h, card_rows, pos[r], kv_row_bytes(f));
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // round to nearest even (a NaN stays a quiet NaN)
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (u & 0x7fffffffu) > 0x7f800000u ? (uint16_t) ((u >> 16) | 0x40u)
                                                                : (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale, uint8_t* __restrict__ idx,
                                   float* __restrict__ qf, float* __restrict__ qw) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * kIdxRowBytes;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

// m16n8k32 e4m3 x e4m3 -> f32 on the block-scaled MMA with both scales 2^0: the products exact, the sums the tensor core's.
__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
}

// grid (key spans, row groups): kScoreRows rows (kIdxHeads A rows each, row-major (row, head)) against kScoreTiles tiles
// of kScoreKeys keys, a warp kScoreRows / kScoreWarps rows. Every (row, head, key) dot is one row of A against one
// column of B over the same four k steps, so a row's scores do not depend on the rows beside it. A tile's scores go
// through shared memory and out a row's keys at a time.
constexpr int kIdxHeads = 4;
constexpr int kScoreKeys = 128, kScoreWarps = 8, kScoreRows = kScoreWarps * 16 / kIdxHeads, kScoreTiles = 4;
constexpr int kScoreLd = kIdxDim + 16;   // smem bytes a row: 36 words, so a fragment's 32 loads hit 32 banks
__global__ void __launch_bounds__(kScoreWarps * 32) idx_scores_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, float* __restrict__ scores,
                                                                      int64_t ld) {
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ int64_t s_n, s_rn[kScoreRows];
    if (threadIdx.x < kScoreRows) {   // a row's keys, 0 when it takes them all
        const int r = r0 + threadIdx.x;
        const int64_t ni = r < rows ? (int64_t) pos[r] + 1 : 0;
        s_rn[threadIdx.x] = ni > top_k ? ni : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int64_t n = 0;   // the most keys a scored row of the group has
        for (int i = 0; i < kScoreRows; ++i) n = s_rn[i] > n ? s_rn[i] : n;
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    __syncthreads();
    const int64_t span0 = (int64_t) blockIdx.x * kScoreKeys * kScoreTiles;
    if (span0 >= s_n) return;
    for (int i = threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    const int g = lane >> 2, t = lane & 3, h = g & 3;
    float wr[2];
    int64_t rn[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int rl = warp * (16 / kIdxHeads) + (g >> 2) + 2 * half, r = r0 + rl;
        wr[half] = s_rn[rl] > 0 ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        rn[half] = s_rn[rl];
    }
    // a thread's words of a tile's keys, loaded a tile ahead
    constexpr int kWords = kScoreKeys * (kIdxDim / 4 + 1), kPer = (kWords + kScoreWarps * 32 - 1) / (kScoreWarps * 32);
    uint32_t pf[kPer];
    const auto fetch = [&](int64_t key0) {
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = threadIdx.x + j * kScoreWarps * 32;
            const int kk = i / (kIdxDim / 4 + 1), c = i % (kIdxDim / 4 + 1);
            const int64_t key = key0 + kk;
            pf[j] = i < kWords && key < s_n ? *reinterpret_cast<const uint32_t*>(idx + (size_t) key * kIdxRowBytes + 4 * c) : 0u;
        }
    };
    fetch(span0);
    // the eight key groups (of eight) a lane sums last: half of the sixteen kept from its partner 4 lanes off, half of
    // those from its partner 8 lanes off
    const int jbase = (h & 1) * 8 + (h & 2) * 2;
#pragma unroll 1
    for (int tile = 0; tile < kScoreTiles; ++tile) {
        const int64_t key0 = span0 + (int64_t) tile * kScoreKeys;
        if (key0 >= s_n) break;
        __syncthreads();   // the last tile's sb is read
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = threadIdx.x + j * kScoreWarps * 32;
            if (i < kWords) {
                const int kk = i / (kIdxDim / 4 + 1), c = i % (kIdxDim / 4 + 1);
                if (c < kIdxDim / 4) *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = pf[j];
                else sks[kk] = __uint_as_float(pf[j]);
            }
        }
        __syncthreads();
        if (tile + 1 < kScoreTiles && key0 + kScoreKeys < s_n) fetch(key0 + kScoreKeys);
        float acc[kScoreKeys / 8][4] = {};
#pragma unroll
        for (int ks = 0; ks < kIdxDim / 32; ++ks) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
            for (int j = 0; j < kScoreKeys / 8; ++j) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
                mma_e4m3(acc[j], a, b0, b1);
            }
        }
        // A row g of the warp's tile is (row warp * 4 + g / 4, head g % 4), row g + 8 the row two further on: the heads of
        // a row are the lanes 4 apart. Their sum (h0 + h1) + (h2 + h3) by a reduce-scatter: each lane keeps the half its
        // partner 4 lanes off sends it, then the half its partner 8 lanes off sends, and writes the eight sums it holds.
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float v[kScoreKeys / 8][2];
#pragma unroll
            for (int j = 0; j < kScoreKeys / 8; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) v[j][e] = wr[half] * fmaxf(acc[j][2 * half + e], 0.0f);
            float s1[kScoreKeys / 16][2];
#pragma unroll
            for (int j = 0; j < kScoreKeys / 16; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float keep = (h & 1) ? v[j + 8][e] : v[j][e], send = (h & 1) ? v[j][e] : v[j + 8][e];
                    s1[j][e] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                }
            const int64_t base = (int64_t) (r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half) * ld;
#pragma unroll
            for (int j = 0; j < kScoreKeys / 32; ++j) {
                float o[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float keep = (h & 2) ? s1[j + 4][e] : s1[j][e], send = (h & 2) ? s1[j][e] : s1[j + 4][e];
                    o[e] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                }
                const int kk = (jbase + j) * 8 + 2 * t;
                const int64_t key = key0 + kk;
                if (key + 1 < rn[half] && !(ld & 1)) {   // a pair 8-byte aligned: the stride even
                    *reinterpret_cast<float2*>(scores + base + key) = make_float2(o[0] * sks[kk], o[1] * sks[kk + 1]);
                } else {
                    if (key < rn[half]) scores[base + key] = o[0] * sks[kk];
                    if (key + 1 < rn[half]) scores[base + key + 1] = o[1] * sks[kk + 1];
                }
            }
        }
    }
}

// An orderable key of a score's bits: a larger score, a larger key.
__device__ __forceinline__ uint32_t order_bits(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

// The top_k of a scored row: the threshold key by a radix select (digits of 11, 11 and 10 bits), then the keys above it
// and the first ties in position order. A row's keys are split over a cluster of CTAs, one contiguous segment each: each
// CTA counts its segment's digits, every CTA sums the cluster's counts from distributed shared memory and takes the same
// digit (the largest whose keys at or above it reach the keys still wanted; 0 when none). A CTA's keys above the
// threshold and at it follow from its own counts of the digits taken, so each writes its segment's choices at the
// offset the segments before it give: output index = (keys above before it) + min(ties before it, ties taken).
// The choice is a function of the row's scores alone, whatever the split.
constexpr int kTopThreads = 512;
constexpr int kTopMaxCta = 8;   // the portable cluster size
constexpr int kTopBins = 2048;
constexpr int kTopCands = 4096;   // a segment's keys at the first digit taken, kept for the last pass when they fit
constexpr int64_t kTopKeysPerCta = 131072;

// Block-wide exclusive scan of `v`; `tot` gets the sum.
__device__ __forceinline__ uint32_t topk_scan(uint32_t v, uint32_t* warp_sums, uint32_t& tot) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint32_t inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    if (lane == 31) warp_sums[w] = inc;
    __syncthreads();
    uint32_t before = 0, all = 0;
#pragma unroll
    for (int j = 0; j < kTopThreads / 32; ++j) {
        const uint32_t x = warp_sums[j];
        before += j < w ? x : 0u;
        all += x;
    }
    __syncthreads();
    tot = all;
    return before + inc - v;
}

// The keys of [i, i + 4) of the segment [lo, hi): a 16-byte load where the row is 16-byte aligned (`vec`; i is a
// multiple of 4), four loads otherwise and at the tail. The scores are read as integers, so a NaN's bits reach its key
// as they are.
__device__ __forceinline__ void topk_keys(const float* __restrict__ s, bool vec, int64_t i, int64_t hi, uint32_t (&k)[4],
                                          bool (&live)[4]) {
    if (vec && i + 4 <= hi) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(s + i));   // the bits as they are
        k[0] = order_bits(v.x), k[1] = order_bits(v.y), k[2] = order_bits(v.z), k[3] = order_bits(v.w);
#pragma unroll
        for (int j = 0; j < 4; ++j) live[j] = true;
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            live[j] = i + j < hi;
            k[j] = live[j] ? order_bits(reinterpret_cast<const uint32_t*>(s)[i + j]) : 0u;
        }
    }
}

__device__ __forceinline__ void topk_row(const float* __restrict__ s, int64_t n, int top_k, int32_t* __restrict__ out,
                                         int rank, int ctas) {
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    __shared__ uint32_t hist[2][kTopBins];
    __shared__ uint32_t tot[kTopBins];
    __shared__ uint32_t cand[kTopCands];
    __shared__ uint32_t s_digit, s_above, s_ncand, s_seg[2];
    __shared__ uint32_t warp_sums[kTopThreads / 32];
    const int tid = threadIdx.x;
    const int64_t per = ((n + ctas - 1) / ctas + 3) / 4 * 4;   // segments start 16 bytes apart
    const bool vec = (reinterpret_cast<uintptr_t>(s) & 15) == 0;   // the row's stride need not be a multiple of four
    const int64_t lo = (int64_t) rank * per < n ? (int64_t) rank * per : n, hi = lo + per < n ? lo + per : n;
    uint32_t pre = 0, mask = 0, want = (uint32_t) top_k, above = 0, ties = 0;
    bool cached = false;   // the last pass reads cand
#pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const int shift = p == 0 ? 21 : p == 1 ? 10 : 0, nb = p == 2 ? 1024 : 2048;
        uint32_t* h = hist[p & 1];
        for (int i = tid; i < nb; i += kTopThreads) h[i] = 0;
        if (tid == 0) {
            s_above = 0;
            if (p == 1) s_ncand = 0;
        }
        __syncthreads();
        const auto count = [&](uint32_t k) {
            const uint32_t d = (k >> shift) & (uint32_t) (nb - 1);
            const unsigned peers = __match_any_sync(__activemask(), d);   // one add per digit a warp holds
            if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&h[d], (uint32_t) __popc(peers));
        };
        if (p == 2 && cached) {
            for (int i = tid; i < (int) s_ncand; i += kTopThreads)
                if ((cand[i] & mask) == pre) count(cand[i]);
        } else {
            const bool keep = p == 1 && cached;   // this pass's keys go to cand for the next
            for (int64_t i = lo + 4 * tid; i < hi; i += 4 * kTopThreads) {
                uint32_t k[4];
                bool live[4];
                topk_keys(s, vec, i, hi, k, live);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (live[j] && (k[j] & mask) == pre) {
                        count(k[j]);
                        if (keep) cand[atomicAdd(&s_ncand, 1u)] = k[j];
                    }
            }
        }
        cl.sync();   // every segment's counts are in
        for (int i = tid; i < nb; i += kTopThreads) {
            uint32_t t = 0;
            for (int c = 0; c < ctas; ++c) t += cl.map_shared_rank(h, c)[i];
            tot[i] = t;
        }
        __syncthreads();
        // tot[d] becomes the keys at digit d or above, a suffix sum
        for (int o = 1; o < nb; o <<= 1) {
            uint32_t v[kTopBins / kTopThreads];
#pragma unroll
            for (int j = 0; j < kTopBins / kTopThreads; ++j) {
                const int i = tid + j * kTopThreads;
                v[j] = i < nb && i + o < nb ? tot[i + o] : 0u;
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < kTopBins / kTopThreads; ++j) {
                const int i = tid + j * kTopThreads;
                if (i < nb) tot[i] += v[j];
            }
            __syncthreads();
        }
        if (tid == 0) s_digit = 0;
        __syncthreads();
        for (int i = tid; i < nb; i += kTopThreads) {
            const uint32_t next = i + 1 < nb ? tot[i + 1] : 0u;
            if (tot[i] >= want && next < want) s_digit = (uint32_t) i;
        }
        __syncthreads();
        const uint32_t d = s_digit, taken = d + 1 < (uint32_t) nb ? tot[d + 1] : 0u;
        // this segment's keys above the digit taken
        uint32_t mine = 0;
        for (int i = tid; i < nb; i += kTopThreads)
            if ((uint32_t) i > d) mine += h[i];
        for (int o = 16; o; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
        if ((tid & 31) == 0 && mine) atomicAdd(&s_above, mine);
        __syncthreads();
        above += s_above;
        if (p == 0) cached = h[d] <= (uint32_t) kTopCands;   // the next pass keeps this segment's keys at d
        if (p == 2) ties = h[d];
        pre |= d << shift;
        mask |= (uint32_t) (nb - 1) << shift;
        want -= taken;
        __syncthreads();
    }
    // the segments before this one: their keys above the threshold and at it
    if (tid == 0) s_seg[0] = above, s_seg[1] = ties;
    cl.sync();
    uint32_t above_before = 0, ties_before = 0;
    for (int c = 0; c < rank; ++c) {
        above_before += cl.map_shared_rank(s_seg, c)[0];
        ties_before += cl.map_shared_rank(s_seg, c)[1];
    }
    cl.sync();   // no CTA leaves while another reads its counts
    // the writes: a thread's four keys in position order; a tie is taken while fewer than `want` came before it, so the
    // ties taken before a thread are min(ties before it, the budget left)
    const uint32_t thr = pre;
    uint32_t base = above_before + (ties_before < want ? ties_before : want), seen = ties_before;   // block-uniform
    for (int64_t c0 = lo; c0 < hi; c0 += 4 * kTopThreads) {
        const int64_t i = c0 + 4 * tid;
        uint32_t k[4] = {};
        bool live[4] = {};
        if (i < hi) topk_keys(s, vec, i, hi, k, live);
        uint32_t nup = 0, ntie = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            nup += live[j] && k[j] > thr;
            ntie += live[j] && k[j] == thr;
        }
        uint32_t all;
        const uint32_t ex = topk_scan(nup << 16 | ntie, warp_sums, all);
        const uint32_t up_before = ex >> 16, tie_before = ex & 0xffffu;
        const uint32_t budget = want > seen ? want - seen : 0u;
        uint32_t at = base + up_before + (tie_before < budget ? tie_before : budget), t = seen + tie_before;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bool tie = live[j] && k[j] == thr;
            if ((live[j] && k[j] > thr) || (tie && t < want)) out[at++] = (int32_t) (i + j);
            t += tie;
        }
        const uint32_t all_tie = all & 0xffffu;
        base += (all >> 16) + (all_tie < budget ? all_tie : budget);
        seen += all_tie;
    }
}

// grid (ctas, rows), a cluster of `ctas` CTAs a row
__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    const int r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;   // the whole cluster
    topk_row(scores + (size_t) r * ld, n, top_k, sel + (size_t) r * top_k, (int) blockIdx.x, (int) gridDim.x);
}

// grid (chunk, row): the chunk's kAttnChunk keys of the row in tiles of kAttnKeys on the BF16 tensor cores, online
// softmax per head; the chunk's max, sum and unnormalised output per head into the scratch. A row's chunks depend on
// its own query and keys alone, so a row computes the same bits in any window.
constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 128;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;

struct Part {
    float m, l;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
// m16n8k16 bf16 x bf16 -> f32
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Four elements of a cache row from element i (a multiple of 4) as BF16, exact: codes widen, BF16 rows copy.
__device__ __forceinline__ uint2 kv_bf16x4(const uint8_t* row, int part, int i, KvFmt f) {
    if (f == KvFmt::Bf16) return *reinterpret_cast<const uint2*>(row + 2 * ((size_t) part * kSdsaHeadDim + i));
    const uint32_t c4 = *reinterpret_cast<const uint32_t*>(row + part * kSdsaHeadDim + i);
    float x[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint8_t c = (uint8_t) (c4 >> (8 * b));
        x[b] = f == KvFmt::Fp8 ? from_e4m3(c) : (float) (int8_t) c;
    }
    return make_uint2(pack_bf16(x[0], x[1]), pack_bf16(x[2], x[3]));
}

struct AttnSmem {
    __nv_bfloat16 k[kAttnKeys][kKvLd];   // the tile's key codes, BF16
    __nv_bfloat16 v[kAttnKeys][kKvLd];   // its value codes
    __nv_bfloat16 p[2][kSdsaMaxHeads][kPLd];   // per value group: probability x value scale
    float s[2][kSdsaMaxHeads][kAttnKeys];      // per key group: the scaled partial dots
    float ks[2][kAttnKeys], vs[2][kAttnKeys];   // per group: key, value scales
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads], alpha[kSdsaMaxHeads];
};

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255: in the dots a warp the keys 8 (w % 4) .. +8 over its
// group's dims; in the output a warp its group's dims 32 (w % 4) .. +32.
__global__ void __launch_bounds__(kAttnThreads) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                              const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
                                                              int heads, int top_k, float scale,
                                                              const uint8_t* __restrict__ cache,
                                                              const uint8_t* __restrict__ cache_h, int64_t card_rows, int fmt, int chunks,
                                                              Part* __restrict__ parts, float* __restrict__ outs, int r0) {
    const int r = r0 + blockIdx.y, c = blockIdx.x, rs = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int64_t k0 = (int64_t) c * kAttnChunk;
    if (k0 >= nk) return;
    const int64_t k1 = min(nk, k0 + kAttnChunk);
    const KvFmt f = (KvFmt) fmt;
    const size_t rb = kv_row_bytes(f);
    __shared__ __align__(16) AttnSmem sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    // the warp's query fragments over its group's dims, BF16, in registers for the chunk
    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (threadIdx.x < kSdsaMaxHeads) {
        sm.m[threadIdx.x] = -INFINITY;
        sm.l[threadIdx.x] = 0.f;
    }
    float o[4][4] = {};
    for (int64_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        const int nt = (int) min((int64_t) kAttnKeys, k1 - t0);
        // stage: a thread 4 elements of a key or value row at a time, the lanes along a row
        for (int i = threadIdx.x; i < kAttnKeys * 2 * (kSdsaHeadDim / 4); i += kAttnThreads) {
            const int kk = i / (2 * (kSdsaHeadDim / 4)), part = (i / (kSdsaHeadDim / 4)) & 1, e = 4 * (i % (kSdsaHeadDim / 4));
            uint2 w = make_uint2(0u, 0u);
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                w = kv_bf16x4(kv_row(cache, cache_h, card_rows, key, rb), part, e, f);
            }
            *reinterpret_cast<uint2*>(part ? &sm.v[kk][e] : &sm.k[kk][e]) = w;
        }
        if (threadIdx.x < kAttnKeys * 4) {
            const int kk = threadIdx.x >> 2, j = threadIdx.x & 3;   // j: key group 0, 1, value group 0, 1
            float sc = 0.f;
            if (kk < nt) {
                const int64_t key = n > top_k ? (int64_t) sel[(size_t) r * top_k + t0 + kk] : t0 + kk;
                sc = f == KvFmt::Bf16 ? 1.f
                                      : reinterpret_cast<const float*>(kv_row(cache, cache_h, card_rows, key, rb) + 2 * kSdsaHeadDim)[j];
            }
            (j < 2 ? sm.ks[j] : sm.vs[j - 2])[kk] = sc;
        }
        __syncthreads();
        // the dots: (16 heads) x (8 keys) over the group's 128 dims, scaled by the keys' group scales
        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.k[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();
        // softmax: a head per 16 lanes, 2 keys a lane
        {
            const int h = threadIdx.x >> 4, kp = (threadIdx.x & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((threadIdx.x & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        __syncthreads();
        // the outputs: (16 heads) x (the warp's 32 dims) += P' x V over the tile's keys
        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.v[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
        if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
        if (g + 8 < heads) *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
    }
    if (threadIdx.x < heads) parts[pi + threadIdx.x] = {sm.m[threadIdx.x], sm.l[threadIdx.x]};
}

// Block per row: each head's chunks merged in order.
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k, int chunks,
                                                             const Part* __restrict__ parts, const float* __restrict__ outs,
                                                             float* __restrict__ out, int r0) {
    const int r = r0 + blockIdx.x, rs = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    for (int i = threadIdx.x; i < heads * kSdsaHeadDim; i += kAttnThreads) {
        const int h = i / kSdsaHeadDim, d = i % kSdsaHeadDim;
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
        float L = 0.f, O = 0.f;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            const float a = expf(parts[pi].m - M);
            L += parts[pi].l * a;
            O += outs[pi * kSdsaHeadDim + d] * a;
        }
        out[((size_t) r * heads + h) * kSdsaHeadDim + d] = O / L;
    }
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    kv_store_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(k, v, ld, pos, c.kv, c.kv_host, c.card_rows, (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    idx_prepare_kernel<<<rows, 32 * (heads + 1), 0, (cudaStream_t) stream>>>(q, kw, ld_kw, k_norm, k_bias, eps, pos, heads,
                                                                             head_scale, c.idx, qf, qw);
    check("idx_prepare");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
    const int64_t span = (int64_t) kScoreKeys * kScoreTiles;
    const dim3 grid((unsigned) ((max_keys + span - 1) / span), (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
    idx_scores_kernel<<<grid, kScoreWarps * 32, 0, (cudaStream_t) stream>>>(qf, qw, pos, rows, top_k, c.idx, scores, ld);
    check("idx_scores");
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    // CTAs a row by the pass's key count: a short row's segment would be all overhead
    const int ctas = (int) std::clamp<int64_t>((max_keys + kTopKeysPerCta - 1) / kTopKeysPerCta, 1, kTopMaxCta);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned) ctas, (unsigned) rows);
    cfg.blockDim = dim3(kTopThreads);
    cfg.stream = (cudaStream_t) stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = (unsigned) ctas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (const cudaError_t e = cudaLaunchKernelEx(&cfg, idx_topk_kernel, scores, ld, pos, top_k, sel); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 idx_topk: ") + cudaGetErrorString(e));
    check("idx_topk");
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        attend_kernel<<<dim3((unsigned) chunks, (unsigned) n), kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, c.kv_host, c.card_rows, (int) c.fmt, chunks, parts, outs,
                                                                                      r0);
        merge_kernel<<<(unsigned) n, kAttnThreads, 0, st>>>(pos, heads, top_k, chunks, parts, outs, out, r0);
    }
    check("sdsa_attend");
}

}  // namespace basalt::models::mistral5
