// src/models/qwen4exp/next/calc/ahead.hpp - a guess at the experts a layer will route to, made two layers before it on a
// stream of its own while the card waits for the CPU.
//
// From what a layer's feed-forward read left, the next layers run once more with each feed-forward half as its shared
// expert alone, up to a router. The pass reads the window's buffers and the running state and writes none of them. If the
// window has moved on by then, the guess is worse and nothing else.
#pragma once

#include "models/qwen4exp/next/data/card.hpp"
#include "models/qwen4exp/next/data/settings.hpp"
#include "next/data/memory.hpp"
#include "next/data/program.hpp"

#include <string>

namespace basalt::qwen4exp {

/// The pass's own rows; what a window writes into its records too.
struct AheadScratch {
    Scratch s;
    float *conv_in = nullptr, *conv_out = nullptr;   ///< [rows][conv_cols]
    float *gates = nullptr, *betas = nullptr;        ///< [rows][delta_heads]
    float* out = nullptr;                            ///< [rows][value_cols] a DeltaNet's output before its norm
};
/// Why the pass does not run with these weights (empty: it does).
std::string ahead_refusal(const Spec& s, const Weights& w);

AheadScratch lay_ahead(const Spec& s, const Settings& set, next::Cursor& c);

/// The scores of the router core::kReadAheadLead layers after `layer`, which the window in flight has just routed, into
/// `scores` in page-locked RAM, [rows][experts].
next::Program ahead_program(const Card& c, const Scratch& window, const AheadScratch& a, int layer, int rows, float* scores);

}  // namespace basalt::qwen4exp
