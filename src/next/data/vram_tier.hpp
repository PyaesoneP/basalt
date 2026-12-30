// src/next/data/vram_tier.hpp - which routed experts have a slot in VRAM.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::next {

struct InSlot {
    int32_t layer = 0, expert = 0, slot = 0;
};

/// The slots and the experts in them. An expert is in one of `slot_of`, `lent`, `away` and `filling`, or has no slot.
struct VramTier {
    int layers = 0, experts = 0;
    int live = 0;                   ///< the layers windows route, the first ones
    int64_t slots = 0, most = 0;    ///< slots with memory behind them now, and at the tier's largest
    std::vector<uint64_t> at;       ///< [most + 1] where a slot starts in the tier's memory; the last one's end
    std::vector<int32_t> slot_of;   ///< [layer * experts + expert] the slot windows read it from, or -1
    std::vector<InSlot> lent;       ///< slots a prompt read borrows: read back after it
    std::vector<InSlot> away;       ///< slots without memory now: read back once they have some
    std::vector<InSlot> filling;    ///< copies on their way
    std::vector<int32_t> taken;     ///< [layer] slots taken of a layer's share, in a tier filled as windows route
};

/// An expert that takes the slot of another.
struct Swap {
    InSlot in, out;
};
/// How a tier follows what windows route: a round of swaps every so many of them (0: never).
struct Following {
    int every = 0;
    int most = 0;          ///< swaps a round
    float keep = 0.85f;    ///< of the counts of what was routed, after a round
};

/// A tier after a change and the experts to copy into slots for it.
struct TierChange {
    VramTier tier;
    std::vector<InSlot> fill;
};

}  // namespace basalt::next
