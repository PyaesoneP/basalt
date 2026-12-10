// include/basalt/models/qwen4exp/kernels/f16_bf16.hpp - FP16 activation rows to BF16, in place.
//
// The prompt path's projections are BF16 GEMMs and take BF16 activations. Three of its producers write FP16 rows (the
// GDN closing norm, the QSA gated attention output and the shared expert's SwiGLU). This converts them where they lie.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// x[i] = bf16(f16(x[i])) for i < n, in place on the bit patterns (round to nearest, ties to even). No-op for n <= 0.
void f16_to_bf16_inplace(uint16_t* x, int64_t n, void* stream);

}  // namespace basalt::kernels
