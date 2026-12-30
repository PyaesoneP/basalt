// src/next/calc/expert_split.hpp - which of a layer's routed experts the CPU pool, the card and a staged copy compute.
//
// The rule is written per pair, so a kernel's threads can each ask it for their own pair and the host can loop over all.
// The split is a function of the layer's routing and residency only.
#pragma once

#include "next/data/expert_split.hpp"

#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define BASALT_BOTH __host__ __device__
#else
#define BASALT_BOTH
#endif

namespace basalt::next {

/// Whether expert `e` has no copy in VRAM.
BASALT_BOTH inline bool is_miss(const Routing& r, const Residency& at, int32_t e) {
    return e >= 0 && e < r.n_expert && at.card[e] == 0;
}

/// Whether pair `i` is the first of the routing to name its expert.
BASALT_BOTH inline bool names_first(const Routing& r, int i) {
    for (int j = 0; j < i; ++j)
        if (r.ids[j] == r.ids[i]) return false;
    return true;
}

/// Whether the expert of pair `i` can be staged: the card can read its bytes, and pair i's row names it once (a staged
/// group holds one pair per row).
BASALT_BOTH inline bool can_stage(const Routing& r, const Residency& at, int i) {
    if (at.ram == nullptr || at.ram[r.ids[i]] == 0) return false;
    const int row = i / r.k * r.k;
    for (int j = row; j < row + r.k; ++j)
        if (j != i && r.ids[j] == r.ids[i]) return false;
    return true;
}

/// The whole layer's split. `share[m]` is how many of m distinct misses are staged (stage_share); the last ones in routing
/// order are, since the pool starts on the first.
LayerSplit split_experts(const Routing& r, const Residency& at, const int32_t* share);

/// The experts of the pool that every pair naming them gives a share below `least`.
std::vector<int32_t> light_experts(const Routing& r, const LayerSplit& split, const float* share, float least);

/// The pool's part of the split.
PoolJobs pool_jobs(const Routing& r, const LayerSplit& split);

/// share[m] for m = 0..max_misses: the count that makes the slower of pool and copy finish soonest, at most `slots`.
/// A tie keeps the smaller count.
std::vector<int32_t> stage_share(const StageRates& rates, int64_t blob_bytes, int max_misses, int slots);

}  // namespace basalt::next
