// src/next/calc/parking.hpp - which conversations are worth a shelf, and what one takes there.
#pragma once

#include "next/data/options.hpp"
#include "next/data/parking.hpp"

#include <vector>

namespace basalt::next {

/// The options' rules. `least_free`: the RAM the machine keeps.
ParkingRules parking_rules(const Options& o, uint64_t least_free);

/// Whether the disk gains from a copy: a short conversation is read again as fast, and one that reaches near the last
/// checkpoint, where the next turn goes on from, is there already.
bool worth_disk(const Leaving& c, const ParkingRules& r);
/// The shelf for it: RAM where there is any, else the disk, unless the request goes on from the last checkpoint.
Shelf shelf_for(const Leaving& c, const ParkingRules& r);

/// The bytes a copy of these rows takes, with `states` running states of `state_bytes`.
uint64_t parked_bytes(const std::vector<CacheRows>& caches, int64_t tokens, uint64_t state_bytes, int64_t states);

/// The copies, none of which reaches across one of these addresses of a cache.
std::vector<RowCopy> cut_at(const std::vector<const uint8_t*>& seams, const std::vector<RowCopy>& copies);

}  // namespace basalt::next
