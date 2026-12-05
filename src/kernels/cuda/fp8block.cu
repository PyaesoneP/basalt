// src/kernels/cuda/fp8block.cu - the FP8 block-scaled matvec and the fp16 dequantizer on the GPU.
#include "basalt/kernels/fp8block.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels::fp8b {
namespace {

// E4M3 to float. A normal code is (1 + m / 8) * 2^(e - 7), built directly as float bits; a subnormal is m * 2^-9.
__device__ __forceinline__ float e4m3_dev(uint32_t code) {
    const uint32_t e = (code >> 3) & 0xFu, m = code & 0x7u;
    const float v = e == 0 ? (float) m * 0.001953125f : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (code & 0x80u) ? -v : v;
}

// One warp per row. Lane l takes the four codes at l * 4 of each 128-column block, so a warp reads 128 contiguous bytes
// per block, and every lane shares the block's scale.
template <int NT>
__global__ void __launch_bounds__(256)
matvec_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales, int64_t rows, int64_t cols,
              const float* __restrict__ x, float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int64_t nbc = cols / kBlock;
    const uint8_t* wr = codes + r * cols;
    const float* sr = scales + (r / kBlock) * nbc;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    for (int64_t cb = 0; cb < nbc; ++cb) {
        const int64_t c = cb * kBlock + lane * 4;
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(wr + c);
        const float s = sr[cb];
        const float w0 = e4m3_dev(packed & 0xFFu), w1 = e4m3_dev((packed >> 8) & 0xFFu);
        const float w2 = e4m3_dev((packed >> 16) & 0xFFu), w3 = e4m3_dev(packed >> 24);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(x + (int64_t) t * cols + c);
            acc[t] += s * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = acc[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) y[(int64_t) t * rows + r] = v;
    }
}

__global__ void dequant_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales, int64_t rows,
                               int64_t cols, uint16_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int64_t r = i / cols, c = i - r * cols;
    const float v = e4m3_dev(codes[i]) * scales[(r / kBlock) * (cols / kBlock) + c / kBlock];
    out[i] = __half_as_ushort(__float2half_rn(v));
}

}  // namespace

void matvec_gpu(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, const float* x, int nt, float* y,
                void* stream) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned) ((rows + 7) / 8)), block(256);
    switch (nt) {
        case 1: matvec_kernel<1><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        case 2: matvec_kernel<2><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        case 3: matvec_kernel<3><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        case 4: matvec_kernel<4><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        case 5: matvec_kernel<5><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        case 6: matvec_kernel<6><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        case 7: matvec_kernel<7><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        case 8: matvec_kernel<8><<<grid, block, 0, st>>>(codes, scales, rows, cols, x, y); break;
        default: break;   // the header's contract: 1 <= nt <= 8
    }
}

void dequant_f16_gpu(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, uint16_t* out, void* stream) {
    const int64_t n = rows * cols;
    dequant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(codes, scales, rows,
                                                                                               cols, out);
}


// ------------------------------------------------------------ routed experts of a decode window
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// Gate and up of one (token, expert) pair: one warp per output row. Both matrices are read in the same pass and the
// SwiGLU is applied on the way out: h = silu(gate) * up.
__global__ void __launch_bounds__(256)
moe_gate_up_kernel(const uint8_t* const* __restrict__ blob, const int32_t* __restrict__ ids,
                   const float* __restrict__ x, float* __restrict__ h, int64_t H, int64_t FF, int K) {
    const int64_t p = blockIdx.y, t = p / K;
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= FF) return;
    const uint8_t* base = blob[ids[p]];
    const uint8_t* cg = base + r * H;
    const uint8_t* cu = base + FF * H + r * H;
    const float* scales = reinterpret_cast<const float*>(base + 3 * H * FF);
    const int64_t nsc = (FF / kBlock) * (H / kBlock);
    const float* sg = scales + (r / kBlock) * (H / kBlock);
    const float* su = scales + nsc + (r / kBlock) * (H / kBlock);
    const float* xt = x + t * H;
    float ag = 0.f, au = 0.f;
    for (int64_t cb = 0; cb < H / kBlock; ++cb) {
        const int64_t c = cb * kBlock + lane * 4;
        const uint32_t pg = *reinterpret_cast<const uint32_t*>(cg + c);
        const uint32_t pu = *reinterpret_cast<const uint32_t*>(cu + c);
        const float4 xv = *reinterpret_cast<const float4*>(xt + c);
        const float dg = e4m3_dev(pg & 0xFFu) * xv.x + e4m3_dev((pg >> 8) & 0xFFu) * xv.y +
                         e4m3_dev((pg >> 16) & 0xFFu) * xv.z + e4m3_dev(pg >> 24) * xv.w;
        const float du = e4m3_dev(pu & 0xFFu) * xv.x + e4m3_dev((pu >> 8) & 0xFFu) * xv.y +
                         e4m3_dev((pu >> 16) & 0xFFu) * xv.z + e4m3_dev(pu >> 24) * xv.w;
        ag += sg[cb] * dg;
        au += su[cb] * du;
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) h[p * FF + r] = (ag / (1.0f + expf(-ag))) * au;
}

// Down projection of one pair: one warp per output row, the input is the pair's SwiGLU row.
__global__ void __launch_bounds__(256)
moe_down_kernel(const uint8_t* const* __restrict__ blob, const int32_t* __restrict__ ids, const float* __restrict__ h,
                float* __restrict__ y, int64_t H, int64_t FF) {
    const int64_t p = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= H) return;
    const uint8_t* base = blob[ids[p]];
    const uint8_t* cd = base + 2 * FF * H + r * FF;
    const float* scales = reinterpret_cast<const float*>(base + 3 * H * FF) + 2 * (FF / kBlock) * (H / kBlock);
    const float* sd = scales + (r / kBlock) * (FF / kBlock);
    const float* hp = h + p * FF;
    float acc = 0.f;
    for (int64_t cb = 0; cb < FF / kBlock; ++cb) {
        const int64_t c = cb * kBlock + lane * 4;
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(cd + c);
        const float4 hv = *reinterpret_cast<const float4*>(hp + c);
        const float dot = e4m3_dev(pk & 0xFFu) * hv.x + e4m3_dev((pk >> 8) & 0xFFu) * hv.y +
                          e4m3_dev((pk >> 16) & 0xFFu) * hv.z + e4m3_dev(pk >> 24) * hv.w;
        acc += sd[cb] * dot;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[p * H + r] = acc;
}

// out[t][r] = sum over k of w[t][k] * y[t * K + k][r], in k order.
__global__ void moe_combine_kernel(const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ out,
                                   int64_t H, int K) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (r >= H) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += w[t * K + k] * y[(t * K + k) * H + r];
    out[t * H + r] = acc;
}

// Grouped form (the native_expert_grouped contract, iq_kernels.cu): live group g (g < *n_groups) has blob grp_ptr[g] and
// entries [grp_start[g], grp_start[g + 1]); entry e reads token ent_tok[e]'s activation row and writes the SwiGLU row
// h[e][:] (gate/up) or out row ent_dst[e] (down). A block row (blockIdx.y) takes groups g = blockIdx.y, + gridDim.y, ...
__global__ void __launch_bounds__(256)
grouped_gate_up_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                       const float* __restrict__ x, float* __restrict__ h, int64_t H, int64_t FF) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= FF) return;   // warp-uniform
    const int G = *n_groups;
    const int64_t nsc = (FF / kBlock) * (H / kBlock);
    for (int g = blockIdx.y; g < G; g += gridDim.y) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* cg = base + r * H;
        const uint8_t* cu = base + FF * H + r * H;
        const float* scales = reinterpret_cast<const float*>(base + 3 * H * FF);
        const float* sg = scales + (r / kBlock) * (H / kBlock);
        const float* su = scales + nsc + (r / kBlock) * (H / kBlock);
        for (int32_t e = grp_start[g]; e < grp_start[g + 1]; ++e) {
            const float* xt = x + (int64_t) ent_tok[e] * H;
            float ag = 0.f, au = 0.f;
            for (int64_t cb = 0; cb < H / kBlock; ++cb) {
                const int64_t c = cb * kBlock + lane * 4;
                const uint32_t pg = *reinterpret_cast<const uint32_t*>(cg + c);
                const uint32_t pu = *reinterpret_cast<const uint32_t*>(cu + c);
                const float4 xv = *reinterpret_cast<const float4*>(xt + c);
                const float dg = e4m3_dev(pg & 0xFFu) * xv.x + e4m3_dev((pg >> 8) & 0xFFu) * xv.y +
                                 e4m3_dev((pg >> 16) & 0xFFu) * xv.z + e4m3_dev(pg >> 24) * xv.w;
                const float du = e4m3_dev(pu & 0xFFu) * xv.x + e4m3_dev((pu >> 8) & 0xFFu) * xv.y +
                                 e4m3_dev((pu >> 16) & 0xFFu) * xv.z + e4m3_dev(pu >> 24) * xv.w;
                ag += sg[cb] * dg;
                au += su[cb] * du;
            }
            ag = warp_sum(ag);
            au = warp_sum(au);
            if (lane == 0) h[(int64_t) e * FF + r] = (ag / (1.0f + expf(-ag))) * au;
        }
    }
}

__global__ void __launch_bounds__(256)
grouped_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                    const float* __restrict__ h, float* __restrict__ out, int64_t H, int64_t FF) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= H) return;   // warp-uniform
    const int G = *n_groups;
    for (int g = blockIdx.y; g < G; g += gridDim.y) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* cd = base + 2 * FF * H + r * FF;
        const float* scales = reinterpret_cast<const float*>(base + 3 * H * FF) + 2 * (FF / kBlock) * (H / kBlock);
        const float* sd = scales + (r / kBlock) * (FF / kBlock);
        for (int32_t e = grp_start[g]; e < grp_start[g + 1]; ++e) {
            const float* hp = h + (int64_t) e * FF;
            float acc = 0.f;
            for (int64_t cb = 0; cb < FF / kBlock; ++cb) {
                const int64_t c = cb * kBlock + lane * 4;
                const uint32_t pk = *reinterpret_cast<const uint32_t*>(cd + c);
                const float4 hv = *reinterpret_cast<const float4*>(hp + c);
                const float dot = e4m3_dev(pk & 0xFFu) * hv.x + e4m3_dev((pk >> 8) & 0xFFu) * hv.y +
                                  e4m3_dev((pk >> 16) & 0xFFu) * hv.z + e4m3_dev(pk >> 24) * hv.w;
                acc += sd[cb] * dot;
            }
            acc = warp_sum(acc);
            if (lane == 0) out[(int64_t) ent_dst[e] * H + r] = acc;
        }
    }
}

// The prompt path's weights: gate/up rows interleaved as the existing gate/up dequantizer writes them (row 2r = gate r,
// row 2r + 1 = up r, each H wide); grid (FF, 2): block (r, p) writes one row.
__global__ void __launch_bounds__(256)
dequant_expert_gu_kernel(const uint8_t* __restrict__ blob, int64_t H, int64_t FF, __half* __restrict__ dst) {
    const int64_t r = blockIdx.x, p = blockIdx.y;
    const int64_t nsc = (FF / kBlock) * (H / kBlock);
    const uint8_t* codes = blob + p * FF * H + r * H;
    const float* scales = reinterpret_cast<const float*>(blob + 3 * H * FF) + p * nsc;
    const float* sr = scales + (r / kBlock) * (H / kBlock);
    __half* out = dst + (2 * r + p) * H;
    for (int64_t c = threadIdx.x; c < H; c += blockDim.x) out[c] = __float2half(e4m3_dev(codes[c]) * sr[c / kBlock]);
}

// The down projection's weights [H][FF] as fp16, row r of the down codes; grid H.
__global__ void __launch_bounds__(256)
dequant_expert_d_kernel(const uint8_t* __restrict__ blob, int64_t H, int64_t FF, __half* __restrict__ dst) {
    const int64_t r = blockIdx.x;
    const int64_t nsc = (FF / kBlock) * (H / kBlock);
    const uint8_t* codes = blob + 2 * FF * H + r * FF;
    const float* scales = reinterpret_cast<const float*>(blob + 3 * H * FF) + 2 * nsc;
    const float* sr = scales + (r / kBlock) * (FF / kBlock);
    __half* out = dst + r * FF;
    for (int64_t c = threadIdx.x; c < FF; c += blockDim.x) out[c] = __float2half(e4m3_dev(codes[c]) * sr[c / kBlock]);
}

}  // namespace

size_t moe_blob_bytes(int64_t H, int64_t FF) {
    const size_t codes = (size_t) 3 * H * FF;
    const size_t scales = 4 * (size_t) (2 * (FF / kBlock) * (H / kBlock) + (H / kBlock) * (FF / kBlock));
    return codes + scales;
}

size_t moe_workspace_bytes(int T, int K, int64_t H, int64_t FF) {
    return (size_t) T * K * (FF + H) * sizeof(float);
}

void moe_decode_gpu(const MoeDecodeArgs& a) {
    cudaStream_t st = static_cast<cudaStream_t>(a.stream);
    const int64_t pairs = (int64_t) a.T * a.K;
    if (pairs <= 0) return;
    moe_gate_up_kernel<<<dim3((unsigned) (a.FF / 8), (unsigned) pairs), 256, 0, st>>>(a.blob, a.ids, a.x, a.h, a.H, a.FF, a.K);
    moe_down_kernel<<<dim3((unsigned) (a.H / 8), (unsigned) pairs), 256, 0, st>>>(a.blob, a.ids, a.h, a.y, a.H, a.FF);
    moe_combine_kernel<<<dim3((unsigned) ((a.H + 255) / 256), (unsigned) a.T), 256, 0, st>>>(a.y, a.wts, a.out, a.H, a.K);
}

void dequant_expert_f16(int64_t H, int64_t FF, const uint8_t* blob, uint16_t* dst_gu, uint16_t* dst_d, void* stream) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    dequant_expert_gu_kernel<<<dim3((unsigned) FF, 2), 256, 0, st>>>(blob, H, FF, reinterpret_cast<__half*>(dst_gu));
    dequant_expert_d_kernel<<<dim3((unsigned) H), 256, 0, st>>>(blob, H, FF, reinterpret_cast<__half*>(dst_d));
}

void grouped_native(int64_t H, int64_t FF, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t grid_groups,
                    const float* x, float* h, float* out, void* stream) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (grid_groups < 1) grid_groups = 1;
    grouped_gate_up_kernel<<<dim3((unsigned) (FF / 8), (unsigned) grid_groups), 256, 0, st>>>(grp_ptr, grp_start, n_groups,
                                                                                               ent_tok, x, h, H, FF);
    grouped_down_kernel<<<dim3((unsigned) (H / 8), (unsigned) grid_groups), 256, 0, st>>>(grp_ptr, grp_start, n_groups,
                                                                                          ent_dst, h, out, H, FF);
}

}  // namespace basalt::kernels::fp8b
