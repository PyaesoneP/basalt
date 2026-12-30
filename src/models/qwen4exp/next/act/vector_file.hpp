// src/models/qwen4exp/next/act/vector_file.hpp - a control vector's GGUF.
#pragma once

#include "models/qwen4exp/next/data/steering.hpp"

namespace basalt::qwen4exp {

/// Throws a Failure when `path` is no control vector.
VectorFile read_vector(const std::string& path, float scale);

}  // namespace basalt::qwen4exp
