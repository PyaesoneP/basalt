// include/basalt/kernels/w16_device.cuh - a plain 16-bit weight (bf16_gemv.hpp's W16) as f32, in device code.
//
// A kernel that reads BF16 or F16 weights takes `bool F16` as a template parameter and its host entry point a W16:
// both conversions are exact, so a weight whose F16 and BF16 forms are one value gives bitwise the same result.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace basalt::kernels {

template <bool F16>
__device__ __forceinline__ float w16_f32(uint16_t v) {
    if constexpr (F16) return __half2float(__ushort_as_half(v));
    else return __uint_as_float((uint32_t) v << 16);
}
/// the low and the high value of two packed in a 32-bit word (the lower address is the low half)
template <bool F16>
__device__ __forceinline__ float w16_lo(uint32_t v) {
    if constexpr (F16) return __half2float(__ushort_as_half((uint16_t) v));
    else return __uint_as_float(v << 16);
}
template <bool F16>
__device__ __forceinline__ float w16_hi(uint32_t v) {
    if constexpr (F16) return __half2float(__ushort_as_half((uint16_t) (v >> 16)));
    else return __uint_as_float(v & 0xffff0000u);
}

}  // namespace basalt::kernels
