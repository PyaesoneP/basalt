// src/next/calc/read_plan.cpp - see read_plan.hpp.
#include "next/calc/read_plan.hpp"

#include <algorithm>

namespace basalt::next {

std::vector<ReadGroup> plan_read(int64_t pos, int64_t n, const std::vector<int64_t>& stops, int rows, int chunks, int64_t group) {
    std::vector<ReadGroup> groups;
    size_t stop = 0;
    for (int64_t at = pos, end = pos + n; at < end;) {
        while (stop < stops.size() && stops[stop] <= at) ++stop;
        const bool cut = stop < stops.size() && stops[stop] <= std::min(at + rows, end);
        const int64_t to = cut ? stops[stop] : std::min(at + rows, end);
        if (groups.empty() || (int) groups.back().chunks.size() == chunks || groups.back().rows + to - at > group) groups.push_back({at, 0, {}});
        ReadGroup& g = groups.back();
        g.chunks.push_back({g.rows, (int) (to - at), cut ? (int) stop : -1});
        g.rows += to - at;
        at = to;
    }
    return groups;
}

std::vector<Stretch> stretches(int64_t pos, int rows, const Stops& stops) {
    std::vector<Stretch> out;
    int first = 0;
    for (size_t i = 0; i < stops.at.size(); ++i) {
        const int64_t to = stops.at[i] - pos;
        if (to <= first || to > rows) continue;
        out.push_back({first, (int) to - first, stops.to[i]});
        first = (int) to;
    }
    if (first < rows) out.push_back({first, rows - first, nullptr});
    return out;
}

int64_t read_ram_rows(const std::vector<ReadGroup>& groups, int rows) {
    size_t most = 0;
    for (const ReadGroup& g : groups) most = std::max(most, g.chunks.size());
    return (int64_t) most * rows;
}

}  // namespace basalt::next
