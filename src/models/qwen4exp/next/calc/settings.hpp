// src/models/qwen4exp/next/calc/settings.hpp - the flags checked against the pack.
#pragma once

#include "models/qwen4exp/next/data/settings.hpp"

namespace basalt::qwen4exp {

Settings read_flags(const Flags& f, const Spec& s);

}  // namespace basalt::qwen4exp
