// src/next/calc/parking.cpp - see parking.hpp.
#include "next/calc/parking.hpp"

#include "next/data/memory.hpp"

#include <algorithm>

namespace basalt::next {

namespace {
constexpr int64_t kDiskLeast = 8192;   // tokens
constexpr int64_t kNear = 4096;        // rows read again rather than stored again
constexpr uint64_t kAnyRam = 1ull << 50;   // bytes: what the machine has free decides
}  // namespace

ParkingRules parking_rules(const Options& o, uint64_t least_free) {
    ParkingRules r;
    if (o.prompt_cache == 0) return r;
    r.ram = o.conversation_cache_slots > 0 ? (uint64_t) o.conversation_cache_mib * kMiB : 0, r.most = o.conversation_cache_slots;
    if (o.batch > 0) r.ram = kAnyRam, r.most = std::max(r.most, o.batch);   // a slot's conversation waits there for its next turn
    r.disk = (uint64_t) o.conversation_cache_disk_mib * kMiB, r.folder = o.conversation_cache_dir;
    r.left_free = std::max((uint64_t) o.conversation_cache_min_free_mib * kMiB, r.disk > 0 ? least_free + kGiB : 0);
    r.least = o.conversation_cache_min_tokens;
    return r;
}

bool worth_disk(const Leaving& c, const ParkingRules& r) {
    if (r.disk == 0 || c.tokens < std::max(kDiskLeast, r.least)) return false;
    const int64_t next = c.deepest > 0 ? c.deepest : c.tokens;
    return c.on_disk == 0 || c.on_disk + kNear < next;
}

Shelf shelf_for(const Leaving& c, const ParkingRules& r) {
    if (c.tokens < std::max<int64_t>(r.least, 1)) return Shelf::None;
    if (r.ram > 0) return Shelf::Ram;
    const bool same = c.kept > 0 && c.kept >= c.deepest;   // all it loses is the last reply
    return !same && worth_disk(c, r) ? Shelf::Disk : Shelf::None;
}

uint64_t parked_bytes(const std::vector<CacheRows>& caches, int64_t tokens, uint64_t state_bytes, int64_t states) {
    uint64_t bytes = (uint64_t) states * (state_bytes + (uint64_t) tokens * 4);
    for (const CacheRows& c : caches)
        for (const CacheRows::Array& a : c.arrays()) bytes += a.bytes;
    return bytes;
}

std::array<uint64_t, 5> bytes_for_good(const CacheRows& now, int64_t rows, int64_t index_rows) {
    std::array<uint64_t, 5> out{};
    const std::array<CacheRows::Array, 5> at = now.arrays();
    const auto pages = (uint64_t) std::clamp<int64_t>(rows - now.page, 0, now.rows), index = (uint64_t) std::clamp<int64_t>(index_rows - 1, 0, now.index_rows);
    for (size_t i = 0; i < 4 && now.rows > 0; ++i) out[i] = at[i].bytes / (uint64_t) now.rows * pages;
    if (now.index_rows > 0) out[4] = at[4].bytes / (uint64_t) now.index_rows * index;
    return out;
}

std::vector<RowCopy> cut_at(const std::vector<const uint8_t*>& seams, const std::vector<RowCopy>& copies) {
    std::vector<RowCopy> out;
    for (const RowCopy& c : copies) {
        const auto seam = std::find_if(seams.begin(), seams.end(), [&](const uint8_t* at) { return at > c.cache && at < c.cache + c.bytes; });
        const uint64_t first = seam == seams.end() ? c.bytes : (uint64_t) (*seam - c.cache);
        out.push_back({c.cache, c.ram, first});
        if (first < c.bytes) out.push_back({c.cache + first, c.ram + first, c.bytes - first});
    }
    return out;
}

}  // namespace basalt::next
