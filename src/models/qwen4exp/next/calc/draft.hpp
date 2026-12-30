// src/models/qwen4exp/next/calc/draft.hpp - the drafter's steps as programs for the card.
//
// The drafter is a layer of its own over a row's final streams and the token drawn from it, with a cache of its own. Before
// it drafts it catches up on the rows a window kept; each step's token starts the next step.
#pragma once

#include "models/qwen4exp/next/data/card.hpp"
#include "models/qwen4exp/next/data/settings.hpp"
#include "next/data/program.hpp"

#include <string>
#include <vector>

namespace basalt::qwen4exp {

/// Why the drafter does not run these weights, or nothing.
std::string draft_refusal(const Weights& w);

/// `rows` rows into the drafter's cache: their streams at `from`, their inputs in d.io.
next::Program catch_up_program(const Card& c, const DraftScratch& d, const float* from, int rows);
/// The same, and the first draft from the last of them.
next::Program first_draft_program(const Card& c, const DraftScratch& d, const float* from, int rows, bool goes_on);
/// Draft `step` (from 1) from the one before; `goes_on`: another may follow.
next::Program next_draft_program(const Card& c, const DraftScratch& d, int step, bool goes_on);

/// DraftScratch::io for rows from `pos` on with the tokens drawn after them, and the drafts after the last row.
std::vector<int32_t> draft_inputs(const Spec& s, const Settings& set, const std::vector<int32_t>& after, int64_t pos);

}  // namespace basalt::qwen4exp
