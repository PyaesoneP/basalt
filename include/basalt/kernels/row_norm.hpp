// include/basalt/kernels/row_norm.hpp - RMS norms and affine LayerNorms of fp32 rows of up to 8192 values.
//
// A call takes T tokens (any T >= 1) and the result for a token does not depend on T. `stream` may be null (the call then
// synchronises).
#pragma once

namespace basalt::kernels {

/// out[t][i] = x[t][i] * rsqrt(mean(x[t]^2) + eps) * w[i], one fp32 row of n (multiple of 4, at most 8192) per token.
void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream);

/// out[t][i] = (x[t][i] - mean) * rsqrt(var + eps) * w[i] + b[i] over one fp32 row of n (multiple of 4, at most 8192)
/// per block: the mean, then the variance of the centred row, each summed warp then block in a fixed order.
void layernorm_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                    void* stream);

/// out[t][i] = (x[t][i] - mean) * rsqrt(var + eps) * w[i] + b[i], with mean and var over the row in double, in index
/// order: the arithmetic a host reference does term for term. One thread a row (n up to 4096).
void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream);

}  // namespace basalt::kernels
