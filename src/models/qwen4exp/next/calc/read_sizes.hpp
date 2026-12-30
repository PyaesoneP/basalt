// src/models/qwen4exp/next/calc/read_sizes.hpp - how a prompt is cut for the memory the VRAM tier can lend.
#pragma once

#include "models/qwen4exp/next/data/settings.hpp"
#include "models/qwen4exp/next/data/spec.hpp"

namespace basalt::qwen4exp {

struct ReadSizes {
    int rows = 0;                ///< a chunk's (0: the prompt is read in windows)
    int chunks = 1;              ///< a group's at most
    int64_t group = 0;           ///< a group's rows at most
    uint64_t ring = 0;           ///< bytes for the experts on their way through the card
    uint64_t buffers = 0;        ///< and for a chunk's buffers
    uint64_t bytes() const { return ring + buffers; }
};

/// A chunk's rows at most.
constexpr int kMostReadRows = 32768;
/// From here on a group reads its layers' experts whole and ahead of their routing: nearly all of them are routed.
constexpr int64_t kWholeLayers = 2048;

/// A chunk's rows at most with all experts in RAM: few enough that a chunk's n-gram rows are read while the one before it
/// computes, and enough that this takes as long as the experts take into the card.
constexpr int kRowsFromRam = 6400;

/// The least tier that a chunk can borrow from.
uint64_t least_tier(const Spec& s, const Settings& set);
/// `n` rows with a tier of `tier` bytes to borrow from: in one chunk where it fits, for the drive is then read once; else in
/// groups of chunks that each find a layer's experts in the ring. `in_ram`: no expert is on the drive alone.
ReadSizes read_sizes(const Spec& s, const Settings& set, int64_t n, uint64_t tier, bool in_ram);

}  // namespace basalt::qwen4exp
