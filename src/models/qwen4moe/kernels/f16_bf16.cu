// src/models/qwen4moe/kernels/f16_bf16.cu - FP16 rows to BF16 in place (see the header).
#include "basalt/models/qwen4moe/kernels/f16_bf16.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

__global__ void f16_to_bf16_kernel(uint16_t* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __half2float(__ushort_as_half(x[i]));
    x[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

}  // namespace

void f16_to_bf16_inplace(uint16_t* x, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, n);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("f16_to_bf16: ") + cudaGetErrorString(e));
}

}  // namespace basalt::kernels
