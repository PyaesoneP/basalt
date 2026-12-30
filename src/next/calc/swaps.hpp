// src/next/calc/swaps.hpp - which experts change places when the VRAM tier follows what windows route.
#pragma once

#include "next/calc/vram_tier.hpp"

#include <cstdint>
#include <vector>

namespace basalt::next {

/// After a round that found far more swaps worth it than it may make, the next one may make so many times as many.
constexpr int kMoreSwaps = 4;

struct SwapRound {
    std::vector<Swap> swaps;   ///< the most gain first
    bool more = false;         ///< far more were worth it
};

/// [layer * experts + expert] the place in the ranking, its length for those not in it.
std::vector<int32_t> places_in(const Ranked& ranking, int layers, int experts);
/// The experts without a slot that `used` [layer * experts + expert] counts enough above those they replace: of any layer
/// where all blobs have the same bytes, else of their own. Of equals the better placed (`places`) comes in, and the worse one goes. `most` swaps, or
/// kMoreSwaps times as many where the last round found `more`.
SwapRound choose_swaps(const VramTier& t, const std::vector<uint64_t>& layer_bytes, const std::vector<float>& used,
                       const std::vector<int32_t>& places, int most, bool more);
/// The experts that go have left their slots, those that come are on their way there.
TierChange swap(VramTier t, const std::vector<Swap>& swaps);
/// The counts a reply starts from: `used`, mostly faded, and what the `rows` of its prompt routed, as if they were a few.
/// Of the experts without a slot only the most routed count.
std::vector<float> counts_after_prompt(std::vector<float> used, const std::vector<uint32_t>& routed, int64_t rows, const VramTier& t);

}  // namespace basalt::next
