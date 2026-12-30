// src/models/qwen4exp/next/calc/read_sizes.cpp - see read_sizes.hpp.
#include "models/qwen4exp/next/calc/read_sizes.hpp"

#include "models/qwen4exp/next/calc/memory.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

namespace {

constexpr int kGrid = 256;
constexpr int kPassing = 96;       // experts in the ring while one chunk reads them in turn
constexpr int kLentPercent = 85;   // of the tier: what is lent has to be read back

uint64_t buffers(const Spec& s, const Settings& set, int64_t rows, int64_t group, bool several) {
    return next::measure([&](next::Cursor& c) { (void) lay_read(s, set, (int) rows, group, several, c); });
}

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

ReadSizes read_sizes(const Spec& s, const Settings& set, int64_t n, int cuts, uint64_t tier) {
    const uint64_t room = tier / 100 * kLentPercent, passing = kPassing * s.max_blob;
    const uint64_t layer = (uint64_t) (s.experts + 1) * s.max_blob;   // (a blob's room is lost where the ring turns)
    const auto rounded = [](int64_t rows) { return (int64_t) next::round_up((uint64_t) rows, kGrid); };
    const auto one_chunk = [&](int64_t rows) { return ReadSizes{(int) rows, 1, rows, passing, buffers(s, set, rows, rows, false)}; };
    if (set.read_rows == 0 || room <= passing) return {};

    const int64_t most = set.read_rows > 0 ? set.read_rows : kMostReadRows, least = std::min<int64_t>(most, kGrid);
    const int64_t alone = std::min(rows_within(s, set, room - passing, 0, rounded(most)), most);
    if (alone < least) return {};
    if (n <= alone && cuts == 0) return one_chunk(set.read_rows > 0 ? most : rounded(n));

    const int64_t together = std::min(n, set.read_group);
    const int64_t shared = room > layer && together > 0 ? std::min(rows_within(s, set, room - layer, together, rounded(most)), most) : 0;
    if (shared < least || (cuts == 0 && together <= alone)) return one_chunk(set.read_rows > 0 ? most : std::min(alone, rounded(n)));
    const int64_t chunks = (together + shared - 1) / shared;
    const int64_t rows = set.read_rows > 0 ? shared : std::min(shared, rounded((together + chunks - 1) / chunks));
    const int64_t group = std::max(rows, together);
    return {(int) rows, (int) chunks + cuts, group, layer, buffers(s, set, rows, group, true)};
}

}  // namespace basalt::qwen4exp
