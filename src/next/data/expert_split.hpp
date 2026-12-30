// src/next/data/expert_split.hpp - where a layer's routed experts run.
#pragma once

#include <cstdint>

namespace basalt::next {

/// The (row, expert) pairs one layer of a window routes at most.
constexpr int kMaxPairs = 256;

/// Where a pair is computed: by the CPU pool, from its slot in VRAM, or on the card from a copy made for this layer.
enum class Tier : int32_t { Cpu = -1, Card = 0, Staged = 1 };

/// A layer's routing: `rows` rows of `k` experts each, row-major.
struct Routing {
    const int32_t* ids = nullptr;
    int rows = 0;
    int k = 0;
    int n_expert = 0;
};

/// Where the layer's experts are: each expert's address in VRAM and in RAM the card can read (0: not there).
struct Residency {
    const unsigned long long* card = nullptr;
    const unsigned long long* ram = nullptr;   ///< null: nothing is ever staged
};

/// The machine's rates for a layer's CPU misses, in bytes per microsecond and microseconds.
struct StageRates {
    double pool_bytes_us = 0;   ///< the CPU pool over distinct experts
    double link_bytes_us = 0;   ///< RAM to the card
    double pool_fix_us = 0;     ///< a layer's fixed cost on the pool
    double stage_fix_us = 0;    ///< a layer's fixed cost of a staged copy
};

/// Every pair's tier, and the staged experts in routing order: staged[i] is copied into staging slot i.
struct LayerSplit {
    Tier tier[kMaxPairs] = {};
    int32_t staged[kMaxPairs] = {};
    int n_staged = 0;
};

/// The CPU pool's work for a layer: the distinct experts it reads, in routing order, and its jobs, each up to kJobRows rows
/// of one expert.
constexpr int kJobRows = 8;
struct PoolJobs {
    struct Job {
        int expert = 0;              ///< into `experts`
        int rows = 0;
        int16_t pair[kJobRows];      ///< the pairs it computes: pair p is row p / k of the layer's inputs
    };
    int n_experts = 0, n_jobs = 0, pairs = 0;
    int32_t experts[kMaxPairs];
    Job jobs[kMaxPairs];
};

/// Where a start's routed pairs were computed so far, and the CPU's time for its part.
struct ExpertCounts {
    int64_t card = 0, staged = 0, cpu = 0;
    int64_t visits = 0;                 ///< layers the pool had a part in
    double read_ms = 0, pool_ms = 0;    ///< waiting for blobs, and the rest of the visits
    int64_t faults = 0, fault_visits = 0, fault_pairs = 0;   ///< pages read from the drive during the pool's work, its visits
    double fault_ms = 0;                                     ///< that had some, their pairs and time
    double file_mb = 0;
    int64_t file_blobs = 0, ram_blobs = 0;
    int64_t swapped = 0;                ///< experts that took another's slot
};

}  // namespace basalt::next
