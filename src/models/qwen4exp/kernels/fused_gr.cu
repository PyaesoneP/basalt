// src/models/qwen4exp/kernels/fused_gr.cu - see include/basalt/models/qwen4exp/kernels/fused_gr.hpp.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "basalt/log.hpp"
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
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void fused_gr_check() {
    if (shape_index() == kA3bShape) q4_a3b::fused_gr_check();
    else q4_flash::fused_gr_check();
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (shape_index() == kA3bShape) q4_a3b::fused_gr_read(a, stream);
    else q4_flash::fused_gr_read(a, stream);
}

void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0) {
    if (shape_index() == kA3bShape) q4_a3b::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    else q4_flash::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    if (shape_index() == kA3bShape) return q4_a3b::fused_gr_supported(n_embd, hc, hc_lr);
    return q4_flash::fused_gr_supported(n_embd, hc, hc_lr);
}

int fused_gr_variant() {
    if (shape_index() == kA3bShape) return q4_a3b::fused_gr_variant();
    return q4_flash::fused_gr_variant();
}

}  // namespace basalt::kernels
