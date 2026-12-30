// src/models/mistral5/next/data/counts.hpp - where the routed pairs were computed, and the CPU's time for its part.
#pragma once

#include <cstdint>

namespace basalt::mistral5 {

/// Since the start.
struct ExpertCounts {
    int64_t card = 0, staged = 0, cpu = 0;
    int64_t visits = 0;                 ///< layers the pool had a part in
    double read_ms = 0, pool_ms = 0;
    int64_t faults = 0, fault_visits = 0, fault_pairs = 0;   ///< pages read from the drive during the pool's work, its visits
    double fault_ms = 0;                                     ///< that had some, their pairs and time
    double file_mb = 0;
    int64_t file_blobs = 0, ram_blobs = 0;
};

}  // namespace basalt::mistral5
