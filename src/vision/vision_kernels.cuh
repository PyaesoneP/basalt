// src/vision/vision_kernels.cuh - the encoder's device kernels (launchers on a stream).
//
// Activations: x is the fp32 residual stream [n][width]; `act` is bf16 (fp16 when `f16`: an EXL3 projector's
// reconstructed FP16 weights), the input of the next product; `g` is the fp32
// output of a product.  q, k, v are fp16 [16 heads][n][80], columns 72..79 zero.
#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::vision {

/// x[t] += patch bias + bilinear position embedding (48x48 table) for the patch at merge-order row t.
void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, cudaStream_t s);
/// tab[t][j] = (cos, sin) of the rotation of pair j (0..35) for merge-order row t.
void launch_rope_table(float* tab, int n, int gx, cudaStream_t s);
/// y[t] = (x[t] - mean) / sqrt(var + eps) * w + b, as bf16 (fp16 when f16); rows of `cols` (1152 or 1024).
void launch_layernorm(const float* x, const float* w, const float* b, void* y, bool f16, int n, int cols, float eps,
                      cudaStream_t s);
/// g [n][3456] + bias, rotary on q and k, split into the fp16 head-major q, k, v.
void launch_qkv_epilogue(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n,
                         cudaStream_t s);
/// Full attention of the queries [q_begin, q_end) over all n tokens, 16 heads of `head_dim` (72): out
/// [q_end - q_begin][16 * head_dim] bf16, fp16 when f16 (head h at columns h * head_dim).
void launch_attention(const __half* q, const __half* k, const __half* v, void* out, bool f16, int n, int q_begin,
                      int q_end, int head_dim, float scale_log2, cudaStream_t s);
/// x[t][c] += g[t][c] + bias[c]
void launch_bias_residual(float* x, const float* g, const float* bias, int n, int cols, cudaStream_t s);
/// y[t][c] = bf16(gelu(g[t][c] + bias[c])), fp16 when f16
void launch_bias_gelu(const float* g, const float* bias, void* y, bool f16, int n, int cols, cudaStream_t s);
/// y[t][c] = g[t][c] + bias[c]
void launch_bias_copy(const float* g, const float* bias, float* y, int n, int cols, cudaStream_t s);


}  // namespace basalt::vision
