// include/basalt/kernels/q8_1_finite.hpp - the q8_1 activation block's scale and sum, and the INT8 K/V group's scale,
// kept finite.
//
// A q8_1 block stores its scale d = amax / 127 and the sum of its 32 raw activations as fp16. A sum past 65504 (one
// massive-activation dimension among 32 values is enough) rounds to inf, and d does past amax = 8.3M; the dot
// products then read inf * 0 = NaN, and a NaN in the residual ends as one token repeated.
// Clamped to the largest finite half, such a block gives an approximate product instead of NaN, and the values are held to the int8 range they then exceed. Every block that was finite before is stored bit for
// bit as before: values in (65504, 65520) round to 65504 anyway, and a finite block's |x / d| is at most 127. A NaN
// stays NaN (the comparisons are false for it), so DBG_NAN still sees one.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "basalt/kernels/f16_bits.hpp"

namespace basalt::kernels {

constexpr float kHalfMax = 65504.0f;

__device__ __forceinline__ float q8_1_finite(const float v) {
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
}

/// An INT8 K/V group's scale for the largest magnitude `amax` of its values, each held by q8_1_finite first: `sf`, the
/// stored fp16 scale `sbits`, is what the codes are quantized against, and a code is at most `qcap`, so that no value
/// a reader forms from it rounds to inf. __fdiv_rn keeps the bits the same under fast math.
struct KvQ8Scale {
    uint16_t sbits;
    float sf;
    int qcap;
};

__device__ __forceinline__ KvQ8Scale kv_q8_scale(const float amax) {
    const uint16_t sbits = amax > 0.0f ? f16_from_f32(__fdiv_rn(amax, 127.0f)) : 0;
    const float sf = f32_from_f16(sbits);
    const int qcap = sf > 0.0f ? (int) fminf(127.0f, floorf(__fdiv_rn(kHalfMax, sf))) : 0;
    return {sbits, sf, qcap};
}

/// The block's quantized value of `xi` for the (finite) scale `d`; `amax` = 0 is an all-zero block.
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum) {
    return make_half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}

}  // namespace basalt::kernels
