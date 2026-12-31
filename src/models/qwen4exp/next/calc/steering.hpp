// src/models/qwen4exp/next/calc/steering.hpp - from the control vector flags and files to what each layer is steered by.
#pragma once

#include "models/qwen4exp/next/data/spec.hpp"
#include "models/qwen4exp/next/data/steering.hpp"
#include "next/data/options.hpp"

namespace basalt::qwen4exp {

SteeringFlags steering_flags(const next::Options& o);

/// The files' directions, scaled and summed. The first layer has none, and those past the last are ignored.
Steering steering_of(const std::vector<VectorFile>& files, const SteeringFlags& f, const Spec& s);

}  // namespace basalt::qwen4exp
