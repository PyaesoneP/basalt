// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace basalt::kernels {
namespace {
__global__ void combine(const float* __restrict__ parts, const float* __restrict__ weights,
                        const float* __restrict__ shared, float* __restrict__ output,
                        int64_t n_embd, int k) {
    // blockIdx.y = the token of a multi-token launch (0 for the single one)
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    float sum = parts[col] * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        sum += parts[int64_t(expert) * n_embd + col] * weights[expert];
    }
    if (shared) sum += shared[col];
    output[col] = sum;
}
bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    combine<<<unsigned((n_embd + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        parts, weights, shared, output, n_embd, int(k));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    combine<<<dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        parts, weights, shared, output, n_embd, int(k));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// DEC_MOE: combine's sum with each entry's row read from its tier (dec_moe.hpp).  A VRAM row is +0.0 + row as the hit add
// of the plain path makes it; the sum is combine's.
namespace {
// The shared expert's per-token gate as its own kernel applied it: a separate IEEE product, never fused into the sum.
__device__ __forceinline__ float sh_mul(float a, float b) {
    float d;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// Four columns a thread with every row loaded before the first add.  The card's rows, the weights and the shared row are
// final before this kernel runs; only the CPU pool's mapped rows are waited for.  WAITC: when the layer has CPU entries one
// thread of the launch waits for the pool's word (cpu_done) and passes the ring on through cpu_seen (device), and the
// others read the pool's rows once it has.  Otherwise a programmatic dependent of dec_moe_wait: they are read after
// pdl_wait.
template<int KM, bool WAITC>
__global__ void dm_combine4_kernel(const float* __restrict__ parts, const float* cpu_rows,
                                   const DmPlan* __restrict__ plan, const float* __restrict__ weights,
                                   const float* __restrict__ shared, float* __restrict__ output, int64_t n_embd, int k,
                                   uint32_t ring, const volatile uint32_t* cpu_done, unsigned* cpu_seen,
                                   const float* __restrict__ sh_gate, bool late) {
    __shared__ int s_kind[16];
    // the next kernel (the hc read) may start its blocks and stage weights while this one waits; `late`: only once the
    // rows waited for are in, so the SMs stay free for other work (the read-ahead's pass) while the CPU computes
    if (!late) pdl_launch_dependents();
    const int64_t tk = blockIdx.y;
    if (threadIdx.x < k) s_kind[threadIdx.x] = plan->kind[tk * k + threadIdx.x];
    const int64_t col = 4 * (int64_t(blockIdx.x) * blockDim.x + threadIdx.x);
    const bool live = col < n_embd;
    weights += tk * k;
    float4 v[KM];
    float w[KM];
    // every entry's card row and weight, the shared row and its gate load in one round with the kinds (a CPU entry's
    // card row is read and not used), so no load waits for an earlier one to arrive
#pragma unroll
    for (int j = 0; j < KM; ++j) {
        if (live && j < k) {
            w[j] = weights[j];
            v[j] = *reinterpret_cast<const float4*>(parts + (tk * k + j) * n_embd + col);
        }
    }
    float4 h = shared && live ? *reinterpret_cast<const float4*>(shared + tk * n_embd + col)
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    const float gt = shared && sh_gate ? sh_gate[tk] : 1.0f;
    __syncthreads();
    if (!live) return;   // (thread 0 of block (0, 0), WAITC's waiter, has column 0)
#pragma unroll
    for (int j = 0; j < KM; ++j) {
        if (j >= k) break;
        if (s_kind[j] >= 0)   // the VRAM tier and the staged share
            v[j] = make_float4(__fadd_rn(0.0f, v[j].x), __fadd_rn(0.0f, v[j].y), __fadd_rn(0.0f, v[j].z),
                               __fadd_rn(0.0f, v[j].w));
    }
    if (shared && sh_gate)   // the shared expert's gate, as its own kernel applied it
        h = make_float4(sh_mul(h.x, gt), sh_mul(h.y, gt), sh_mul(h.z, gt), sh_mul(h.w, gt));
    if constexpr (WAITC) {
        // cpu_seen only ever steps through a window's rings in order, so holding this ring means this ring's word was seen
        const bool cpu = plan->counts[2] > 0;
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            if (cpu) {
                st_release_gpu(cpu_seen, ring | 0x80000000u);   // waiting for the pool
                while (*cpu_done < ring) __nanosleep(64);
                __threadfence_system();
            }
            st_release_gpu(cpu_seen, ring);
        }
        if (cpu)
            while (ld_acquire_gpu(cpu_seen) != ring) __nanosleep(32);
    } else {
        pdl_wait();
    }
    if (late) pdl_launch_dependents();
    // every mapped row's load is issued before the first one is used
#pragma unroll
    for (int j = 0; j < KM; ++j) {
        if (j >= k) break;
        if (s_kind[j] < 0) v[j] = __ldcv(reinterpret_cast<const float4*>(cpu_rows + (tk * k + j) * n_embd + col));
    }
    float sx = v[0].x * w[0], sy = v[0].y * w[0], sz = v[0].z * w[0], sw = v[0].w * w[0];
#pragma unroll
    for (int j = 1; j < KM; ++j) {
        if (j >= k) break;
        sx += v[j].x * w[j];
        sy += v[j].y * w[j];
        sz += v[j].z * w[j];
        sw += v[j].w * w[j];
    }
    if (shared) { sx += h.x; sy += h.y; sz += h.z; sw += h.w; }
    *reinterpret_cast<float4*>(output + tk * n_embd + col) = make_float4(sx, sy, sz, sw);
}
}  // namespace

void dec_moe_combine(const float* parts, const float* cpu_rows_m, const DmPlan* plan, const float* weights,
                     const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok, uint32_t ring, void* stream,
                     const volatile uint32_t* cpu_done, unsigned* cpu_seen, const float* shared_gate, bool late) {
    if (!stream || n_embd <= 0 || n_embd % 4 != 0 || k < 1 || k > 10 || n_tok < 1 ||
        (cpu_done != nullptr && cpu_seen == nullptr))
        throw std::invalid_argument("dec_moe_combine requires a stream, a width of whole fours, 1..10 experts, tokens");
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(unsigned((n_embd / 4 + 127) / 128), (unsigned) n_tok);
    cfg.blockDim = dim3(128);
    cfg.stream = static_cast<cudaStream_t>(stream);
    cfg.attrs = at;
    cfg.numAttrs = cpu_done == nullptr ? 1 : 0;
    const int ki = int(k);
    if (cpu_done != nullptr)
        (void) cudaLaunchKernelEx(&cfg, dm_combine4_kernel<10, true>, parts, cpu_rows_m, plan, weights, shared, output,
                                  n_embd, ki, ring, cpu_done, cpu_seen, shared_gate, late);
    else
        (void) cudaLaunchKernelEx(&cfg, dm_combine4_kernel<10, false>, parts, cpu_rows_m, plan, weights, shared, output,
                                  n_embd, ki, ring, cpu_done, cpu_seen, shared_gate, late);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
