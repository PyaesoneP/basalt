// src/models/qwen4exp/next/data/card.hpp - everything on the card a program names.
#pragma once

#include "basalt/kernels/rope_scaling.hpp"
#include "models/qwen4exp/next/data/buffers.hpp"
#include "models/qwen4exp/next/data/weights.hpp"

namespace basalt::qwen4exp {

/// The model and the conversation's buffers, by address.
struct Card {
    const Spec& spec;
    const Weights& w;
    const State& state;
    const Records& records;
    const ExpertTables& experts;
    const Exchange& io;
    const bk::RopeScaling& rope;
    const RouteChanges& routes;
    int blocks = 0;            ///< its shader modules
    bool looks_ahead = false;  ///< another stream's work runs while a layer waits for the CPU
};

}  // namespace basalt::qwen4exp
