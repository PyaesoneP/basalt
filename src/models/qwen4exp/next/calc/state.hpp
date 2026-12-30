// src/models/qwen4exp/next/calc/state.hpp - what a conversation carries from token to token beside its caches, as a checkpoint
// holds it.
#pragma once

#include "models/qwen4exp/next/calc/ngrams.hpp"
#include "models/qwen4exp/next/data/buffers.hpp"
#include "models/qwen4exp/next/data/settings.hpp"
#include "next/data/parking.hpp"
#include "next/data/program.hpp"

#include <string>
#include <vector>

namespace basalt::qwen4exp {

/// The bytes of a saved state; the two tokens before its position are the last ones.
size_t state_bytes(const Spec& s);
/// Which of the state's parts: what a layer's mixer leaves, by its index; what the n-gram rows do; all of them.
constexpr int kNgramPart = -2, kWholeState = -1;
/// The state copied into `host` (save) or back from it, but for those tokens.
next::Program state_program(const Spec& s, const State& st, uint8_t* host, bool save, int part = kWholeState);

/// The caches' rows below `pos`: each attention layer's, then the drafter's.
std::vector<next::CacheRows> rows_of(const Spec& s, const Settings& set, const State& st, int64_t pos);
/// What the bytes of the state and of the rows depend on beside the pack.
std::string state_form(const Settings& set);

/// Where a saved state has them.
inline Past* past_in(const Spec& s, uint8_t* host) { return reinterpret_cast<Past*>(host + state_bytes(s) - sizeof(Past)); }

}  // namespace basalt::qwen4exp
