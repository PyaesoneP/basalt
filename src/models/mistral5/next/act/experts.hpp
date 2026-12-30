// src/models/mistral5/next/act/experts.hpp - the routed experts through a run: which have a slot in VRAM, the CPU's part
// of every window, and the slots a prompt or a picture borrows.
//
// Between windows the tables on the card and their host copies are the same; both change only there. The host copies are
// what the bell's thread reads, so the card and the CPU split a layer from the same data.
//
// Threads: the bell's (compute), the CPU pool's, the copier's readers, and one that copies the experts a window admitted
// into free slots. begin_window joins the last.
#pragma once

#include "basalt/core/file_expert_source.hpp"
#include "basalt/core/kv_arena.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/mistral5/next/calc/forward.hpp"
#include "models/mistral5/next/data/plan.hpp"
#include "next/act/bell.hpp"
#include "next/act/blob_copier.hpp"
#include "next/act/device.hpp"
#include "next/calc/vram_tier.hpp"

#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace basalt::mistral5 {

struct ExpertsStart {
    core::FileRange blobs;
    std::string layout;                 ///< experts.layout's text
    next::Ranked ranking;               ///< a profile's, empty without one
    std::string save_to;                ///< --expert-profile-save, empty: nothing is saved
    uint64_t direct_cache = 0;          ///< --direct-cache-gib
    int workers = 0;                    ///< --pool-workers
    kernels::cpu::PoolAffinity affinity = kernels::cpu::PoolAffinity::Auto;
    bool affinity_given = false;
};

/// The expert pairs windows computed and the CPU's time for its own, since the start.
struct ExpertCounts {
    int64_t card = 0, staged = 0, cpu = 0;
    int64_t visits = 0;                 ///< layers the pool had a part in
    double read_ms = 0, pool_ms = 0;
    int64_t faults = 0, fault_visits = 0, fault_pairs = 0;   ///< pages read from the drive during the pool's work, its visits
    double fault_ms = 0;                                     ///< that had some, their pairs and time
    double file_mb = 0;
    int64_t file_blobs = 0, ram_blobs = 0;
};

class Experts {
public:
    Experts(next::Device& card, const Spec& spec, const Settings& set, const ExpertTables& tables, ExpertsStart start);
    ~Experts();

    /// The VRAM tier with its first experts copied in, then the RAM copy of the next ones (--resident-budget-gib).
    void open_tier(const TierPlan& plan);
    /// The slots with memory behind them become `slots`.
    void resize(int64_t slots);
    int64_t slots() const { return tier_.slots; }

    /// Before a window or a draft: what the last one routed is counted, the tables are the tier's.
    void begin_window();
    /// After its launches: the choices of its rows and of the draft steps before it on their way back.
    void end_window(int rows, int drafts);
    /// Throws when the CPU's part of a window failed.
    void check() const { bell_->check(); }
    TierUse use() const;

    /// The last slots, one a expert of a layer, for a prompt's layers or a picture; their experts are off the card.
    std::vector<unsigned long long> lend();
    /// The borrowed slots' own experts copied back in.
    void take_back();
    bool can_lend() const { return tier_.slots >= spec_.experts; }

    next::BlobCopier& copier() { return *copier_; }
    core::FileExpertSource& source() { return src_; }
    ExpertCounts counts() const;
    int workers() const { return pool_->workers(); }
    bool ranked() const { return !ranking_.empty(); }
    void save_profile(const char* why) const;

private:
    void compute(int layer, int rows);
    void publish();
    void publish_ram();
    void learn();
    void land();
    void fill(const std::vector<next::InSlot>& list);
    void change(next::TierChange c);
    void check_first_slot(const next::InSlot& p);
    void open_ram_copy();

    next::Device& card_;
    const Spec& spec_;
    const Settings& set_;
    ExpertTables t_;
    core::FileExpertSource src_;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    std::unique_ptr<next::BlobCopier> copier_;
    next::Ranked ranking_;
    std::string save_to_;

    next::VramTier tier_;
    core::KvArena slots_;
    uint64_t stride_ = 0;
    std::thread filler_;
    std::string fill_failed_;

    // the tables as the card has them: [layer][expert] an address in VRAM, in RAM (empty: nothing is staged)
    std::vector<unsigned long long> card_at_, ram_at_;
    std::vector<int32_t> share_, no_share_;
    uint64_t places_ = 0;
    bool off_card_ = true;

    next::Region log_;
    int log_rows_ = 0, log_drafts_ = 0;
    std::vector<double> heat_;
    int64_t card_pairs_ = 0;

    // the bell's thread
    struct alignas(64) Act { uint8_t bytes[kernels::cpu::kNativeActBytes]; };
    std::vector<Act> acts_;
    std::vector<kernels::cpu::ExpertJobMulti> jobs_;
    mutable std::mutex counts_mu_;
    ExpertCounts counts_;
    std::unique_ptr<next::Bell> bell_;   // last: its thread ends before what it reads goes
};

}  // namespace basalt::mistral5
