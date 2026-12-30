// src/next/calc/expert_counts.cpp - see expert_counts.hpp.
#include "next/calc/expert_counts.hpp"

#include <algorithm>
#include <format>

namespace basalt::next {

std::string work_text(const ExpertCounts& now, const ExpertCounts& was, int64_t steps, int64_t steps_saved) {
    const int64_t card = now.card - was.card, staged = now.staged - was.staged, cpu = now.cpu - was.cpu;
    if (card + staged + cpu == 0) return {};
    const double ms = now.pool_ms - was.pool_ms;
    return std::format("expert pairs: {} on the card, {} staged, {} on the CPU ({:.1f}% on the card); the CPU waited {:.0f} ms on blobs "
                       "and computed {:.0f} ms ({:.0f} us a pair), {} pages read from the drive; drafter steps {} ({} saved){}", card, staged, cpu,
                       100.0 * (double) (card + staged) / (double) (card + staged + cpu), now.read_ms - was.read_ms, ms,
                       1000 * ms / (double) std::max<int64_t>(cpu, 1), now.faults - was.faults, steps, steps_saved,
                       (now.none > was.none ? std::format("; {} left out", now.none - was.none) : "") +
                           (now.swapped > was.swapped ? std::format("; {} experts swapped into the card", now.swapped - was.swapped) : ""));
}

}  // namespace basalt::next
