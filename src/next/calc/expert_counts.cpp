// src/next/calc/expert_counts.cpp - see expert_counts.hpp.
#include "next/calc/expert_counts.hpp"

#include <algorithm>
#include <format>

namespace basalt::next {
namespace {

/// "(3864 us, 168 us a pair)": what a layer's visit took.
std::string each_text(int64_t visits, double ms, int64_t pairs) {
    const auto us = [&](int64_t n) { return 1000 * ms / (double) std::max<int64_t>(n, 1); };
    return std::format("({:.0f} us, {:.0f} us a pair)", us(visits), us(pairs));
}

}  // namespace

std::string work_text(const ExpertCounts& now, const ExpertCounts& was, int64_t steps, int64_t steps_saved) {
    const int64_t card = now.card - was.card, staged = now.staged - was.staged, cpu = now.cpu - was.cpu;
    if (card + staged + cpu == 0) return {};
    const int64_t slow = now.fault_visits - was.fault_visits, slow_pairs = now.fault_pairs - was.fault_pairs;
    const double ms = now.pool_ms - was.pool_ms, slow_ms = now.fault_ms - was.fault_ms;
    return std::format("expert pairs: {} on the card, {} staged, {} on the CPU ({:.1f}% on the card); the CPU waited {:.0f} ms on blobs "
                       "and computed {:.0f} ms, in {} layers that read {} pages from the drive {} and {} that read none {}; drafter "
                       "steps {} ({} saved){}", card, staged, cpu,
                       100.0 * (double) (card + staged) / (double) (card + staged + cpu), now.read_ms - was.read_ms, ms,
                       slow, now.faults - was.faults, each_text(slow, slow_ms, slow_pairs), now.visits - was.visits - slow,
                       each_text(now.visits - was.visits - slow, ms - slow_ms, cpu - slow_pairs), steps, steps_saved,
                       now.swapped > was.swapped ? std::format("; {} experts swapped into the card", now.swapped - was.swapped) : "");
}

}  // namespace basalt::next
