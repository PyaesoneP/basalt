// include/basalt/core/w16.hpp - the 16-bit format of a plain 16-bit weight, for the kernels that take BF16 or F16.
#pragma once

#include "basalt/core/weights.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

namespace basalt::core {

/// The kernels' name for a 16-bit weight's format (is_w16 must hold).
inline basalt::kernels::W16 w16_format(const WeightRef& w) {
    return w.kind == WeightKind::F16InF32 ? basalt::kernels::W16::F16 : basalt::kernels::W16::Bf16;
}

}  // namespace basalt::core
