// src/next/calc/vram_tier.hpp - the VRAM tier's changes, each a new tier from the old one.
#pragma once

#include "next/data/vram_tier.hpp"

#include <cstddef>
#include <utility>

namespace basalt::next {

using Ranked = std::vector<std::pair<int32_t, int32_t>>;   ///< (layer, expert) pairs, the most used first

inline size_t index_of(const VramTier& t, const InSlot& p) { return (size_t) p.layer * (size_t) t.experts + (size_t) p.expert; }

/// Where slots start (VramTier::at): `n` slots of `bytes` each.
std::vector<uint64_t> even_slots(int64_t n, uint64_t bytes);
/// The same with a slot for each of the ranking's experts of live layers, as large as its layer's blobs, as far as `room`
/// and `most` go.
std::vector<uint64_t> ranked_slots(const Ranked& ranking, const std::vector<uint64_t>& layer_bytes, int experts, int live, uint64_t room, int64_t most);
/// What slots can take of `room` bytes backed `granule` at a time, where kernels read `past` bytes past the last one.
constexpr uint64_t slot_room(uint64_t room, uint64_t granule, uint64_t past) {
    const uint64_t whole = room / granule * granule;
    return whole > past ? whole - past : 0;
}
/// Of a tier's bytes, the most that work between windows borrows.
constexpr int kLentPercent = 85;
/// The first slot such work may borrow.
inline int64_t first_lent(const VramTier& t) { return t.slots * (100 - kLentPercent) / 100; }
/// The slots that lie whole in the first `room` bytes.
int64_t slots_within(const std::vector<uint64_t>& at, uint64_t room);
/// The last slots that make `bytes` in one piece, at least one.
int64_t slots_from_end(const VramTier& t, uint64_t bytes);

/// An empty tier of the slots `at` places; `fill` is the ranking's first experts of live layers, one a slot.
TierChange open_tier(int layers, int experts, int live, std::vector<uint64_t> at, const Ranked& ranking);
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
std::vector<unsigned long long> addresses(const VramTier& t, uint64_t base);
/// Whether some expert of a live layer has no slot windows read.
bool some_off(const VramTier& t);
/// [layer * experts + expert] whether the expert has a slot, lent and unbacked ones included.
std::vector<uint8_t> holds(const VramTier& t);

/// The bytes the tier shares with a conversation's caches, which have `caches` of them, when `leave` of the card are to be free:
/// now `free` are, the tier takes `tier` and is worth nothing below `least`; at most `most`.
uint64_t room_leaving(uint64_t leave, uint64_t free, uint64_t tier, uint64_t caches, uint64_t least, uint64_t most);

}  // namespace basalt::next
