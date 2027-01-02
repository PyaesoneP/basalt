// include/basalt/program/defaults.hpp - defaults shared by engine launchers.
#pragma once

#include <cstdint>

namespace basalt::program {

/// The context of every model without --max-context.
inline constexpr int64_t kDefaultContext = 8192;

}  // namespace basalt::program
