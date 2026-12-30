// src/models/mistral5/next/act/experts.hpp - the routed experts through a run: the tiers they are in, and the CPU's part of
// every window.
//
// What the bell's thread reads (the host copies of the tiers' tables) changes only between windows, so the card and the
// CPU split a layer from the same data.
//
// Threads: the bell's (compute), the CPU pool's, the copier's readers and the tiers' own.
#pragma once

#include "models/mistral5/next/calc/forward.hpp"
#include "models/mistral5/next/data/plan.hpp"
#include "next/act/bell.hpp"
#include "next/act/cpu_experts.hpp"
#include "next/act/expert_tiers.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::mistral5 {

struct ExpertsStart {
    core::FileRange blobs;
    std::string layout;                 ///< experts.layout's text
    next::Ranked ranking;               ///< a profile's, empty without one
    std::string save_to;                ///< --expert-profile-save, empty: nothing is saved
    uint64_t direct_cache = 0;          ///< --direct-cache-gib
    next::PoolStart pool;
};

class Experts {
public:
    Experts(next::Device& card, const Spec& spec, const Settings& set, const ExpertTables& tables, ExpertsStart start);

    /// The VRAM tier in `room` bytes of the card, `elastic` of which may be asked back; then the RAM copy of the next
    /// experts (--resident-budget-gib).
    void open_tier(uint64_t room, uint64_t elastic);
    /// The VRAM tier keeps to `room` bytes.
    void resize(uint64_t room) { tiers_->resize(room); }
    int64_t slots() const { return tiers_->slots(); }
    /// The slots within `room` bytes.
    int64_t slots_in(uint64_t room) const { return next::slots_within(tiers_->tier().at, tiers_->usable(room)); }

    /// Before a window or a draft: what the last one routed is counted, the tables are the tiers'.
    void begin_window();
    /// After its launches: the choices of its rows and of the draft steps before it on their way back.
    void end_window(int rows, int drafts);
    /// Throws when the CPU's part of a window failed.
    void check() const { bell_->check(); }
    TierUse use() const { return {tiers_->slots() > 0, tiers_->off_card(), !tiers_->ram_at().empty()}; }

    /// The last slots, one a expert of a layer, for a prompt's layers or a picture; their experts are off the card.
    std::vector<unsigned long long> lend() { check(); return tiers_->lend(spec_.experts); }
    /// The borrowed slots' own experts copied back in.
    void take_back();
    bool can_lend() const { return tiers_->slots() >= spec_.experts; }

    next::BlobCopier& copier() { return *copier_; }
    next::ExpertCounts counts() const;
    void save_profile(const char* why) const;

private:
    void compute(int layer, int rows);
    void learn();

    next::Device& card_;
    const Spec& spec_;
    const Settings& set_;
    ExpertTables t_;
    std::string save_to_;
    core::FileExpertSource src_;
    std::unique_ptr<next::CpuExperts> cpu_;
    std::unique_ptr<next::BlobCopier> copier_;
    std::unique_ptr<next::ExpertTiers> tiers_;
    std::vector<int32_t> share_, no_share_;

    next::Region log_;
    int log_rows_ = 0, log_drafts_ = 0;
    int64_t card_pairs_ = 0;
    std::unique_ptr<next::Bell> bell_;   // last: its thread ends before what it reads goes
};

}  // namespace basalt::mistral5
