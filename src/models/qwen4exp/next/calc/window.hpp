// src/models/qwen4exp/next/calc/window.hpp - a decode window and its commit as programs for the card.
//
// A window runs the last token and the drafts after it through every layer. It reads the conversation's running state and
// leaves its rows' records beside it; once the kept rows are known, the commit replays them into the state. A row's
// result does not depend on the other rows of its window.
//
// The program is launched once and then runs along with the CPU: a layer's ring tells the CPU which of its experts are
// off the card, and the layer's combine waits for their results.
#pragma once

#include "models/qwen4exp/next/data/buffers.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "models/qwen4exp/next/data/weights.hpp"
#include "next/calc/program.hpp"

#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/rope_scaling.hpp"
#include "basalt/kernels/sampler.hpp"

#include <string>
#include <vector>

namespace basalt::qwen4exp {

/// The model and the conversation's buffers, by address.
struct Card {
    const Spec& spec;
    const Weights& w;
    const State& state;
    const Records& records;
    const ExpertTables& experts;
    const Exchange& io;
    bk::RopeScaling rope;
    int blocks = 0;            ///< its shader modules
    bool looks_ahead = false;  ///< another stream's work runs while a layer waits for the CPU
};

/// Why windows do not run these weights, or nothing.
std::string window_refusal(const Spec& s, const Weights& w);

/// A window of `rows` rows whose inputs are in the exchange: the logits of each in s.logits.
next::Program window_program(const Card& c, const Scratch& s, int rows);

/// The kept rows of the last window into the state, as far as the next window needs it first; the DeltaNet layers after
/// the first follow beside the next window (or by late_commit_program).
next::Program commit_program(const Card& c);
next::Program late_commit_program(const Card& c);

/// The conversation back at position 0.
next::Program reset_program(const Card& c);

/// A window's inputs as the exchange has them. `rotary`: the rows' positions for the rotary embedding.
struct WindowInputs {
    std::vector<int32_t> tokens, step, pos;
};
WindowInputs window_inputs(const Spec& s, int most_rows, const std::vector<int32_t>& tokens, int64_t pos, const std::vector<int32_t>& rotary);

/// What a commit of the first `kept` rows of a window at `pos` reads: that count and the last kept row, the rows'
/// positions (-1: dropped), and the commit's number (from 1).
std::vector<int32_t> commit_words(int kept, int64_t pos, int most_rows, int32_t number);

}  // namespace basalt::qwen4exp
