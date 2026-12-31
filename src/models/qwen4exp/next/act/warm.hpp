// src/models/qwen4exp/next/act/warm.hpp - between two layers the CPU pool brings the expert the next one will likely ask it for
// (calc/warm) from RAM into its caches.
//
// Threads: the pool's, idle otherwise; its next batch ends the work. start() and stop() belong to the thread that runs the
// pool's batches.
#pragma once

#include "basalt/core/file_expert_source.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/qwen4exp/next/calc/warm.hpp"

#include <atomic>
#include <vector>

namespace basalt::qwen4exp {

class Warm {
public:
    /// Copies the routers from the card.
    Warm(bk::cpu::ExpertPool& pool, core::FileExpertSource& src, const Spec& spec, const Weights& weights, int most_rows);
    ~Warm() { stop(); }

    /// `blocks`: the inputs of the layer before `layer`; `slot`: [expert] of `layer`, -1 off the card.
    void start(int layer, const uint8_t* blocks, int rows, const int32_t* slot);
    void stop() { pool_.idle_stop(); }

private:
    void work(int worker, int workers, const std::atomic<bool>& stop);
    void read(int worker, int workers, const std::atomic<bool>& stop);

    bk::cpu::ExpertPool& pool_;
    core::FileExpertSource& src_;
    const Spec& spec_;
    RouterGuess routers_;
    std::vector<float> scores_;
    // the work under way
    int layer_ = 0, rows_ = 0;
    const uint8_t* blocks_ = nullptr;
    const int32_t* slot_ = nullptr;
    const uint8_t* blob_ = nullptr;   // written by the last worker to score, read once chosen_
    alignas(64) std::atomic<int> scored_{0};
    alignas(64) std::atomic<bool> chosen_{false};
};

}  // namespace basalt::qwen4exp
