// src/next/calc/expert_counts.hpp - the log's line on the experts' work between two readings of the counts.
#pragma once

#include "next/data/expert_split.hpp"

#include <string>

namespace basalt::next {

/// `steps`: the drafter's in that time, and those a draft_end left out. Empty when no expert ran.
std::string work_text(const ExpertCounts& now, const ExpertCounts& was, int64_t steps, int64_t steps_saved);

}  // namespace basalt::next
