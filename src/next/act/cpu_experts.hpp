// src/next/act/cpu_experts.hpp - the CPU pool's part of a layer: its experts' blobs from RAM or the drive, and their products.
//
// Threads: the pool's. One thread at a time calls compute(); counts() may be called from another.
#pragma once

#include "basalt/core/file_expert_source.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "next/data/expert_split.hpp"

#include <memory>
#include <mutex>
#include <vector>

namespace basalt::next {

struct PoolStart {
    int workers = 0;                    ///< --pool-workers
    kernels::cpu::PoolAffinity affinity = kernels::cpu::PoolAffinity::Auto;
    bool affinity_given = false;
};

class CpuExperts {
public:
    CpuExperts(core::FileExpertSource& src, const PoolStart& start, int most_rows);

    /// Computes a layer's jobs for the routing they were made from: row r's input is at rows + r * width, pair p's result
    /// goes to results + p * width. Returns once all of them are written.
    void compute(int layer, const kernels::cpu::NativeFmt& format, const Routing& r, const PoolJobs& work, const float* rows,
                 int64_t width, float* results);
    /// Pairs the card computed from copies of its own.
    void count_staged(int64_t pairs);
    ExpertCounts counts() const;
    kernels::cpu::ExpertPool& pool() { return *pool_; }

private:
    core::FileExpertSource& src_;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    struct alignas(64) Act { uint8_t bytes[kernels::cpu::kNativeActBytes]; };
    std::vector<Act> acts_;
    std::vector<kernels::cpu::ExpertJobMulti> jobs_;
    mutable std::mutex mu_;
    ExpertCounts counts_;
};

}  // namespace basalt::next
