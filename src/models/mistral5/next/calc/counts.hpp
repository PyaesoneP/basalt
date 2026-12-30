// src/models/mistral5/next/calc/counts.hpp - the log's line on the experts' work between two readings of the counts.
#pragma once

#include "models/mistral5/next/data/counts.hpp"

#include <string>

namespace basalt::mistral5 {

/// `steps`: the drafter's in that time, and those a draft_end left out.
std::string work_text(const ExpertCounts& now, const ExpertCounts& was, int64_t steps, int64_t steps_saved);

}  // namespace basalt::mistral5
