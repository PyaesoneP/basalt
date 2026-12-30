// src/models/qwen4exp/next/act/experts.hpp - the routed experts through a run: the tiers they are in, and the CPU's part of
// every window.
//
// The card routes a layer, says in the layer's ring where each expert runs, and goes on with its own. The thread that
// launched the window serves the rings one after another; what they were routed by changes only between windows.
//
// Threads: the caller's, the CPU pool's, the copier's readers and the tiers' own.
#pragma once

#include "models/qwen4exp/next/act/warm.hpp"
#include "models/qwen4exp/next/data/buffers.hpp"
#include "models/qwen4exp/next/data/settings.hpp"
#include "next/act/cache_room.hpp"
#include "next/act/cpu_experts.hpp"
#include "next/act/expert_start.hpp"

#include <functional>
#include <memory>

namespace basalt::qwen4exp {

class Experts {
public:
    /// `blobs`: the pack's section of experts, empty where its layout names their places in the file.
    Experts(next::Device& card, const Spec& spec, const Settings& set, const ExpertTables& tables, const Exchange& io,
            const core::FileRange& blobs, next::ExpertStart start, const Weights& weights);
    ~Experts();

    next::ExpertTiers& tiers() { return *tiers_; }
    core::FileExpertSource& source() { return src_; }
    next::BlobCopier& copier() { return *copier_; }
    /// [expert] the slots of a layer's experts, -1 without one.
    const int32_t* slots_of(int layer) const { return tiers_->tier().slot_of.data() + (int64_t) layer * spec_.experts; }
    int workers() const { return cpu_->pool().workers(); }
    /// The RAM copy's bytes: the budget given, else what fits.
    uint64_t ram_copy() const;
    /// The VRAM tier in its share of the card, then the RAM copy of the next experts.
    void open_tier(const next::CacheRoom::Share& share);
    /// As the programs name them; they stay where they are once the tier is open.
    const ExpertTables& tables() const { return t_; }

    /// Before a window's launch: the tables are the tiers'.
    void begin_window() { tiers_->settle(); }
    /// Computes the CPU's part of each layer of the window in flight as the card asks for it; `routed` is told first.
    void serve(int rows, const std::function<void(int layer)>& routed);
    /// After a failure: the card waits for nothing any more, and what it computes is worth nothing.
    void let_go() const;

    next::ExpertCounts counts() const;
    void save_profile(const char* why) const;

private:
    uint64_t headroom() const;
    void await(int layer) const;
    void compute(int layer, int rows);
    void leave_out(int layer, const next::Routing& r, const float* share, next::LayerSplit& split);

    next::Device& card_;
    const Spec& spec_;
    const Settings& set_;
    ExpertTables t_;
    const Exchange& io_;
    std::string save_to_;
    core::FileExpertSource src_;
    std::unique_ptr<next::CpuExperts> cpu_;
    std::unique_ptr<Warm> warm_;
    std::unique_ptr<next::BlobCopier> copier_;
    std::unique_ptr<next::ExpertTiers> tiers_;
    std::vector<int32_t> routed_;   // the window's, as the tiers count them
    int64_t card_pairs_ = 0, left_out_ = 0;
};

}  // namespace basalt::qwen4exp
