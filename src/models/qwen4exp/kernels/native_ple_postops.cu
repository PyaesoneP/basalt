// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// the qwen4exp graph and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_gr_norm.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kFlash;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 2, "each shape runs its own copy of this file's code and has a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "native_ple_postops_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "native_ple_postops_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history, const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (shape_index() == kA3bShape) q4_a3b::native_ple_postops(projected_key, hidden, value, history, w, b, stream);
    else q4_flash::native_ple_postops(projected_key, hidden, value, history, w, b, stream);
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w, float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (shape_index() == kA3bShape) q4_a3b::native_ple_postops_batch(key, hidden, value, history, w, query_norm, gated, gate, T, stream);
    else q4_flash::native_ple_postops_batch(key, hidden, value, history, w, query_norm, gated, gate, T, stream);
}

void native_ple_window(const PleWindowArgs& a, const PleWeights& w, void* stream) {
    if (shape_index() == kA3bShape) q4_a3b::native_ple_window(a, w, stream);
    else q4_flash::native_ple_window(a, w, stream);
}

}  // namespace basalt::kernels
