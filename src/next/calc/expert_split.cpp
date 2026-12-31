// src/next/calc/expert_split.cpp - see expert_split.hpp.
#include "next/calc/expert_split.hpp"

#include <algorithm>

namespace basalt::next {

LayerSplit split_experts(const Routing& r, const Residency& at, const int32_t* share) {
    LayerSplit s;
    const int n = r.rows * r.k;
    int misses = 0, eligible = 0;
    int first[kMaxPairs];   // the pairs whose expert could be staged, in routing order
    for (int i = 0; i < n; ++i) {
        const bool miss = is_miss(r, at, r.ids[i]);
        s.tier[i] = miss || r.ids[i] < 0 || r.ids[i] >= r.n_expert ? Tier::Cpu : Tier::Card;
        if (!miss || !names_first(r, i)) continue;
        ++misses;
        if (can_stage(r, at, i)) first[eligible++] = i;
    }
    s.n_staged = std::min<int>(share[misses], eligible);
    for (int g = 0; g < s.n_staged; ++g) {
        s.staged[g] = r.ids[first[eligible - s.n_staged + g]];
        for (int i = 0; i < n; ++i)
            if (r.ids[i] == s.staged[g]) s.tier[i] = Tier::Staged;
    }
    return s;
}

std::vector<int32_t> light_experts(const Routing& r, const LayerSplit& split, const float* share, float least) {
    std::vector<int32_t> out;
    for (int i = 0; i < r.rows * r.k; ++i) {
        if (split.tier[i] != Tier::Cpu || !names_first(r, i)) continue;
        float most = 0;
        for (int j = i; j < r.rows * r.k; ++j)
            if (r.ids[j] == r.ids[i]) most = std::max(most, share[j]);
        if (most < least) out.push_back(r.ids[i]);
    }
    return out;
}

PoolJobs pool_jobs(const Routing& r, const LayerSplit& split) {
    PoolJobs p;
    int open[kMaxPairs];   // [into experts] its job with room
    for (int i = 0; i < r.rows * r.k; ++i) {
        const int32_t e = r.ids[i];
        if (split.tier[i] != Tier::Cpu || e < 0 || e >= r.n_expert) continue;
        const int at = (int) (std::find(p.experts, p.experts + p.n_experts, e) - p.experts);
        const bool first = at == p.n_experts;
        if (first) p.experts[p.n_experts++] = e;
        if (first || p.jobs[open[at]].rows == kJobRows) {
            open[at] = p.n_jobs++;
            p.jobs[open[at]].expert = at;
        }
        PoolJobs::Job& job = p.jobs[open[at]];
        job.pair[job.rows++] = (int16_t) i;
        ++p.pairs;
    }
    return p;
}

std::vector<int32_t> stage_share(const StageRates& rates, int64_t blob_bytes, int max_misses, int slots) {
    std::vector<int32_t> share((size_t) max_misses + 1, 0);
    const double pool_us = (double) blob_bytes / rates.pool_bytes_us, link_us = (double) blob_bytes / rates.link_bytes_us;
    for (int m = 1; m <= max_misses; ++m) {
        double best = rates.pool_fix_us + m * pool_us;
        for (int s = 1; s <= std::min(m, slots); ++s) {
            const double t = std::max(rates.pool_fix_us + (m - s) * pool_us, rates.stage_fix_us + s * link_us);
            if (t < best) { best = t; share[(size_t) m] = s; }
        }
    }
    return share;
}

}  // namespace basalt::next
