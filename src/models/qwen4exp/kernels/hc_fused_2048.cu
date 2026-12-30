// src/models/qwen4exp/kernels/hc_fused_2048.cu - the fused read of the 2048-wide shape: see hc_fused.cu.
#include "hc_fused_ops.cuh"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
#define HC_NS hc_2048
#define HC_SHAPE models::qwen4exp::kA3b
#include "hc_fused_body.inc"
#undef HC_NS
#undef HC_SHAPE
}  // namespace basalt::kernels
