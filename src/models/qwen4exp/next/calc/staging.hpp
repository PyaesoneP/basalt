// src/models/qwen4exp/next/calc/staging.hpp - how many of a layer's experts off the card a window has copied to it from RAM.
#pragma once

#include "models/qwen4exp/next/data/spec.hpp"

#include <vector>

namespace basalt::qwen4exp {

/// The slots for copies made through a layer, each of the largest layer's size.
int staging_slots(const Spec& s);
/// [layer][bk::kDmCap + 1] the experts copied for each count of a layer's experts off the card: the CPU computes the others
/// in about the time the copies take.
std::vector<int32_t> staged_shares(const Spec& s);

}  // namespace basalt::qwen4exp
