#pragma once

#include <optional>

namespace basalt::program { struct CommonOptions; }

namespace basalt::program::cli {

// An exit code for --gpu-plan or a failed choice; otherwise the chosen card is applied (the CUDA view narrowed to it) and
// the start line before the load printed.
std::optional<int> select_gpu(const CommonOptions& o);

}  // namespace basalt::program::cli
