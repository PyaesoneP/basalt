// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// 12.0, a discrete Blackwell card (cmake/target_arch.cmake). Every "is this card ours" check reads these names, so no
// file spells the number.
#pragma once

#include <string>

namespace basalt::core {

inline constexpr int kCudaCC = 120;
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// "sm_120", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

}  // namespace basalt::core
