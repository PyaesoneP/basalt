// src/models/qwen4exp/kernels/dec_moe_tail.cuh - the device-planned tail's own kernels for FP8 block-128 experts, and the
// tail's launchers for those and for the EXL3 experts (one TU: dec_moe.cu). Both read the route's plan through DmTailLists
// and write the CUDA0 tier's rows where the combine reads them.
#pragma once

namespace basalt::kernels {
namespace {

// Two E4M3 codes in the low 16 bits of p (the low byte first) as two floats: the sm_89+ convert, exact in FP16.
__device__ __forceinline__ float2 dm_fp8_pair(uint32_t p) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t) p));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float dm_tail_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// 16 codes (one uint4, its bytes in order) dotted with 16 floats
__device__ __forceinline__ float dm_fp8_dot16(const uint4 c, const float* xv) {
    const uint32_t w[4] = {c.x, c.y, c.z, c.w};
    float d = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 p0 = dm_fp8_pair(w[q] & 0xFFFFu), p1 = dm_fp8_pair(w[q] >> 16);
        d += p0.x * xv[4 * q] + p0.y * xv[4 * q + 1] + p1.x * xv[4 * q + 2] + p1.y * xv[4 * q + 3];
    }
    return d;
}

// Gate and up, FF / 4 output rows a block: block (x, y) makes rows 4x .. 4x + 3 of the groups y, y + gridDim.y, ...
// Warps 0-3 take gate's rows, warps 4-7 up's. Each entry's gate and up values meet in shared memory and leave as
// h = silu(gate) * up, as the grouped FP8 kernel computes them. A lane keeps its row's codes for the group in registers
// (NJ uint4s, 512 columns a step), so every code is read once per group.
template <int H, int FF>
__global__ void __launch_bounds__(256) dm_fp8_gu_kernel(const unsigned long long* __restrict__ ptr,
                                                        const int32_t* __restrict__ start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ tok, const float* __restrict__ x,
                                                        float* __restrict__ h) {
    constexpr int NJ = H / 512, NB = H / 128, NSC = (FF / 128) * NB;
    __shared__ __align__(16) float sx[H];
    __shared__ float sv[2][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, z = warp >> 2, rr = warp & 3;
    const int row = blockIdx.x * 4 + rr;
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptr[g]);
        const uint8_t* codes = blob + (size_t) z * FF * H + (size_t) row * H + (size_t) lane * 16;
        const float* sc = reinterpret_cast<const float*>(blob + (size_t) 3 * H * FF) + z * NSC + (row / 128) * NB;
        uint4 c[NJ];
        float s[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            c[j] = *reinterpret_cast<const uint4*>(codes + j * 512);
            s[j] = sc[4 * j + (lane >> 3)];
        }
        for (int e = start[g]; e < start[g + 1]; ++e) {
            __syncthreads();   // the previous entry's reads of sx and sv are done
            const float4* xt = reinterpret_cast<const float4*>(x + (size_t) tok[e] * H);
            for (int i = threadIdx.x; i < H / 4; i += blockDim.x) reinterpret_cast<float4*>(sx)[i] = xt[i];
            __syncthreads();
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < NJ; ++j) acc += s[j] * dm_fp8_dot16(c[j], sx + j * 512 + lane * 16);
            acc = dm_tail_warp_sum(acc);
            if (lane == 0) sv[z][rr] = acc;
            __syncthreads();
            if (threadIdx.x < 4) {
                const float gv = sv[0][threadIdx.x], uv = sv[1][threadIdx.x];
                h[(size_t) e * FF + blockIdx.x * 4 + threadIdx.x] = gv / (1.0f + expf(-gv)) * uv;
            }
        }
    }
}

// The down rows: block (x, y) makes rows 8x + warp of the groups y, y + gridDim.y, ... Each entry's h row is staged in
// shared memory and dotted with the row's codes, which the lane keeps in registers as above.
template <int H, int FF>
__global__ void __launch_bounds__(256) dm_fp8_down_kernel(const unsigned long long* __restrict__ ptr,
                                                          const int32_t* __restrict__ start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ dst, const float* __restrict__ h,
                                                          float* __restrict__ out) {
    constexpr int NK = FF / 512, NB = FF / 128, NSC = (H / 128) * NB;
    __shared__ __align__(16) float sh[FF];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptr[g]);
        const uint8_t* codes = blob + (size_t) 2 * FF * H + (size_t) row * FF + (size_t) lane * 16;
        const float* sc = reinterpret_cast<const float*>(blob + (size_t) 3 * H * FF) + 2 * NSC + (row / 128) * NB;
        uint4 c[NK];
        float s[NK];
#pragma unroll
        for (int j = 0; j < NK; ++j) {
            c[j] = *reinterpret_cast<const uint4*>(codes + j * 512);
            s[j] = sc[4 * j + (lane >> 3)];
        }
        for (int e = start[g]; e < start[g + 1]; ++e) {
            __syncthreads();
            const float4* ht = reinterpret_cast<const float4*>(h + (size_t) e * FF);
            for (int i = threadIdx.x; i < FF / 4; i += blockDim.x) reinterpret_cast<float4*>(sh)[i] = ht[i];
            __syncthreads();
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < NK; ++j) acc += s[j] * dm_fp8_dot16(c[j], sh + j * 512 + lane * 16);
            acc = dm_tail_warp_sum(acc);
            if (lane == 0) out[(size_t) dst[e] * H + row] = acc;
        }
    }
}

}  // namespace

bool dec_moe_tail_formats_ok(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) {
    const bool one_type = (up_type < 0 || up_type == gu_type) && gu_type == d_type;
    if (fp8b::is_expert_type(gu_type) && one_type) return n_embd == 2048 && n_ff == 512;   // the FP8 kernels' shape
    if (exl3n::is_type(gu_type) && one_type) return exl3n::enabled() && n_embd % 128 == 0 && n_ff % 128 == 0;
    return false;
}

void dec_moe_fp8_tail(const DmTailLists& l, const float* xf, float* h, float* out, int n_embd, int n_ff, int cap,
                      void* stream) {
    const int gy = cap < 32 ? cap : 32;   // the kernels stride over the groups: any count of block rows covers them
    cudaStream_t s = (cudaStream_t) stream;
    if (n_embd == 2048 && n_ff == 512) {
        dm_fp8_gu_kernel<2048, 512><<<dim3(512 / 4, (unsigned) gy), 256, 0, s>>>(l.ptr, l.start, l.n_groups, l.tok, xf, h);
        dm_fp8_down_kernel<2048, 512><<<dim3(2048 / 8, (unsigned) gy), 256, 0, s>>>(l.ptr, l.start, l.n_groups, l.dst, h,
                                                                                    out);
    } else {
        basalt::log::error("basalt", "dec_moe_fp8_tail: no kernels for n_embd %d / n_ff %d", n_embd, n_ff);
        std::exit(1);
    }
    check("dec_moe_fp8_tail");
}

void dec_moe_exl3_tail(const DmTailLists& l, const NativeExpertLayout& L, const void* xq, float* h, float* out,
                       unsigned int* sync, void* stream) {
    exl3n::persistent_experts(L.gu_type, L.x3_suh, L.x3_svh, L.x3_tr, (int) L.n_embd, (int) L.n_ff, l.ptr, l.start,
                              l.n_groups, l.dst, l.tok, xq, h, out, sync, stream);
}

}  // namespace basalt::kernels
