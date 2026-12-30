// src/next/calc/vram_tier.hpp - the VRAM tier's changes, each a new tier from the old one.
#pragma once

#include "next/data/vram_tier.hpp"

#include <cstddef>
#include <utility>

namespace basalt::next {

using Ranked = std::vector<std::pair<int32_t, int32_t>>;   ///< (layer, expert) pairs, the most used first

inline size_t index_of(const VramTier& t, const Placed& p) { return (size_t) p.layer * (size_t) t.experts + (size_t) p.expert; }

/// An empty tier of `slots` slots; `fill` is the ranking's first experts of live layers, one a slot.
TierChange open_tier(int layers, int experts, int live, int64_t slots, const Ranked& ranking);
/// The copies on their way have landed.
VramTier landed(VramTier t);
/// The tier's last `n` slots given to a prompt read, and taken back (their experts are then to be copied in again).
VramTier lend(VramTier t, int n);
TierChange take_back(VramTier t);
/// The tier with memory behind its first `slots` slots only.
TierChange resize(VramTier t, int64_t slots);
/// The experts `routed` names (as index_of) that have no slot take a free one of their layer's share, `most` at once.
TierChange admit(VramTier t, const std::vector<int32_t>& routed, int most);

/// [layer * experts + expert] the address windows read the expert from, 0 without one.
std::vector<unsigned long long> addresses(const VramTier& t, uint64_t base, uint64_t stride);
/// Whether some expert of a live layer has no slot windows read.
bool some_off(const VramTier& t);
/// [layer * experts + expert] whether the expert has a slot, lent and unbacked ones included.
std::vector<uint8_t> holds(const VramTier& t);

}  // namespace basalt::next
