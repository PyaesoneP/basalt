// src/models/qwen4exp/kernels/qsa_decode_attn.cu - see include/basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp.
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/kernels/kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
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
#include "qsa_decode_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "qsa_decode_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (shape_index() == kA3bShape) q4_a3b::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
    else q4_flash::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    if (shape_index() == kA3bShape) return q4_a3b::qsa_decode_attn_scratch_floats(cap, s);
    return q4_flash::qsa_decode_attn_scratch_floats(cap, s);
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (shape_index() == kA3bShape) q4_a3b::qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream);
    else q4_flash::qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream);
}

}  // namespace basalt::kernels
