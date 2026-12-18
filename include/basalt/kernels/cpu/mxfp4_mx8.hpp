// include/basalt/kernels/cpu/mxfp4_mx8.hpp - MXFP4 expert rows against MXFP8 activations (AVX2 + FMA), the reference's
// arithmetic for Mistral 5's routed experts: the activations are rounded to MXFP8 (E4M3 codes with one UE8M0 scale per
// 32 values) and kept as the floats they stand for, so the products read them as fp32.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// y = x rounded to MXFP8 (n a multiple of 32) by the reference's rule: per 32 values the UE8M0 scale s from
/// ratio = amax * fl(1 / 448) rounded up to a power of two (a subnormal ratio only above 2^-127; s at most 254), each
/// value times 1 / 2^(s - 127) rounded to the nearest E4M3 (ties to even, saturating at 448), times 2^(s - 127). A block
/// at s = 0 (amax 0, or the ratio at most 2^-127) becomes zeros of x's signs. y may be x.
void mxfp8_round_rows(const float* x, float* y, int64_t n);

/// out[t][r] = w_r . a[t] for rows [r0, r1): rows of ggml block_mxfp4 (k / 32 blocks of 17 bytes, `row_bytes` apart) and
/// fp32 activations [nt][k] (k a multiple of 32). A token's result does not depend on nt.
void mxfp4_f32_rows(const uint8_t* w, size_t row_bytes, int k, const float* const* act, int nt, float* const* out, int r0,
                    int r1);

}  // namespace basalt::kernels::cpu
