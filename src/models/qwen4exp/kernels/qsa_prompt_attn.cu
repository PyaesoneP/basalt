// src/models/qwen4exp/kernels/qsa_prompt_attn.cu - see include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp.
#include <cstdlib>
#include <cstring>
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/kernels/kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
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
#include "qsa_prompt_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "qsa_prompt_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::qsa_prompt_attn_batch(q, pools, ids, steps, cap, s, attn, n_q, stream);
    return q4_flash::qsa_prompt_attn_batch(q, pools, ids, steps, cap, s, attn, n_q, stream);
}

}  // namespace basalt::kernels
