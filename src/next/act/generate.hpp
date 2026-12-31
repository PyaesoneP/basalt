// src/next/act/generate.hpp - the run without a server: a prompt's ids read, then tokens drawn one a window, each id printed.
#pragma once

#include "next/act/engine.hpp"

namespace basalt::next {

void generate(Engine& engine, const Options& o, const std::vector<int32_t>& prompt, const std::vector<int32_t>& eos);

}  // namespace basalt::next
