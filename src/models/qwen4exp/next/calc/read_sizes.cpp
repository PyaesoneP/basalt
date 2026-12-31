// src/models/qwen4exp/next/calc/read_sizes.cpp - see read_sizes.hpp.
#include "models/qwen4exp/next/calc/read_sizes.hpp"

#include "models/qwen4exp/next/calc/memory.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/vram_tier.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

namespace {

constexpr int kGrid = 256;          // whole blocks of the recurrence, so that no cut between chunks changes a row
constexpr int kPassing = 96;       // experts in the ring while one chunk reads them in turn

uint64_t buffers(const Spec& s, const Settings& set, int64_t rows, int64_t group, bool several) {
    return next::measure([&](next::Cursor& c) { (void) lay_read(s, set, (int) rows, group, several, c); });
}

/// Room for `n` experts, as aligned as the buffers after it have to be.
uint64_t ring(const Spec& s, int n) { return next::round_up((uint64_t) n * s.max_blob, next::kAlign); }

/// The most rows a chunk has room for beside a ring, on the grid, up to `most`. `together`: a group's, of several chunks.
int64_t rows_within(const Spec& s, const Settings& set, uint64_t room, int64_t together, int64_t most) {
    int64_t fits = 0, tried = most / kGrid + 1;
    while (tried - fits > 1) {
        const int64_t mid = (fits + tried) / 2, rows = mid * kGrid;
        (buffers(s, set, rows, std::max(rows, together), together > 0) <= room ? fits : tried) = mid;
    }
    return fits * kGrid;
}

}  // namespace

uint64_t least_tier(const Spec& s, const Settings& set) {
    return (ring(s, kPassing) + buffers(s, set, kGrid, kGrid, false)) / next::kLentPercent * 100 + 100;
}

ReadSizes read_sizes(const Spec& s, const Settings& set, int64_t n, uint64_t tier, uint64_t on_drive) {
    const bool each_reads = on_drive <= kDriveAChunk;
    const uint64_t room = tier / 100 * next::kLentPercent, passing = ring(s, kPassing);
    const uint64_t layer = ring(s, s.experts + 1);   // (a blob's room is lost where the ring turns)
    const auto rounded = [](int64_t rows) { return (int64_t) next::round_up((uint64_t) rows, kGrid); };
    const auto one_chunk = [&](int64_t rows) { return ReadSizes{(int) rows, 1, rows, passing, buffers(s, set, rows, rows, false)}; };
    if (set.read_rows == 0 || room <= passing) return {};

    const auto evenly = [&](int64_t rows, int64_t chunk) {   // (so that the last is no sliver)
        const int64_t chunks = (rows + chunk - 1) / chunk;
        return std::min(chunk, rounded((rows + chunks - 1) / chunks));
    };
    const int64_t most = rounded(set.read_rows > 0 ? set.read_rows : each_reads ? std::min<int64_t>(set.read_most, kRowsAtOnce) : set.read_most);
    const int64_t alone = rows_within(s, set, room - passing, 0, most);
    if (alone == 0) return {};
    if (n <= alone || each_reads) return one_chunk(evenly(n, alone));

    const int64_t together = std::min(n, set.read_group);
    const int64_t shared = room > layer && together > 0 ? rows_within(s, set, room - layer, together, most) : 0;
    if (shared == 0 || together <= alone) return one_chunk(alone);
    const int64_t rows = evenly(together, shared), group = std::max(rows, together);
    return {(int) rows, (int) ((together + shared - 1) / shared), group, layer, buffers(s, set, rows, group, true)};
}

}  // namespace basalt::qwen4exp
