// src/models/mistral5/experts.hpp - the routed experts: the VRAM tier's (core::ExpertCache, filled by the expert profile
// as qwen4exp fills its cache) from a device table of blobs, the others computed by the CPU pool from the pack
// (core::FileExpertSource) beside the card's work, handed off through a doorbell in mapped memory.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {
class ExpertPool;
}
namespace basalt::core {
class FileExpertSource;
}

namespace basalt::models::mistral5 {

class Mistral5Model;

/// Each layer's device table holds the card address of every expert on the card and 0 for the others. A decode window's
/// grouped product computes the pairs whose expert has an address (the others are masked out of its sort); when any
/// pair's expert is off the card the layer rings a doorbell in mapped memory (moe_ring) and a host thread spinning on it
/// has the CPU pool compute those pairs from the pack into mapped rows, which the card's merge (moe_merge) takes once the
/// ticket is done. A layer without such a pair neither rings nor waits.
///
/// The VRAM tier: --expert-cache slots (0: auto, the room the session leaves less --vram-reserve-mib), filled at the
/// start with the hottest experts of the --expert-profile ranking (or --expert-profile-save's file from an earlier run).
/// Without a profile the slots fill as the windows route, each layer its share, a few experts a window. The last
/// n_expert slots are the prompt path's loan (lend): their experts leave the tables during a layer-major read and are
/// read back after it (give_back).
///
/// The tables follow the placement a window late: a window's choices are counted when the next window begins
/// (begin_window), and the copies it starts land before the window after (they are waited for, so where a pair is
/// computed never depends on a copy's timing).
class Experts {
public:
    ~Experts();
    /// `rows`: mapped host rows [kMoePairs][n_latent] the host's pairs land in.
    static std::unique_ptr<Experts> make(const Mistral5Model& m, float* rows, std::string& err);

    /// Some expert of a layer the windows run is off the card: windows hand those pairs off. It changes only in
    /// begin_window, lend and give_back, and a captured window's graph holds the hand-off or not, so graphs key on it.
    bool off_card() const;
    /// Layer l's device table: n_expert blob addresses on the card, 0 off it.
    const unsigned long long* tab(int l) const;
    /// The staged PCIe share (--resident-budget-gib's RAM copy): a window's last distinct CPU misses with a
    /// host-RAM blob are copied into staging slots on the card and computed there (moe_stage, kernels.hpp), so
    /// the table a window reads is `tab` with those experts pointed at staging. Without a RAM copy (or when
    /// staging had no room) there is no share and the live table is `tab` itself.
    bool staged() const;
    /// VRAM the share's staging slots are planned to take (0: no share); the session's prompt-path room counts it,
    /// so staging never takes the prompt layer's loan room.
    uint64_t stage_bytes() const;
    /// Layer l's live table for a window: `tab` rebuilt with the window's staged experts (eff_tab when staged,
    /// `tab` itself otherwise). stage_plan must have run for the layer before a window reads it; ring and merge
    /// take this table, so a staged pair is card-side there and only the remaining misses ring the doorbell. The
    /// card-resident product reads `tab` itself; the staged product reads this table (its staged experts only).
    const unsigned long long* live_tab(int l) const;
    /// The pairs' tiers of the last stage_plan (0 on the card, 1 staged, -1 the CPU pool), device [kMoePairs]:
    /// the staged product's mask source.
    const int32_t* stage_kind() const;
    /// The staged share of layer l's window, in three ordered pieces (the fork's pattern): stage_copy forks
    /// `stream` (after the router) to the share's high-priority stream and copies the chosen blobs from host RAM
    /// into staging there - it derives the split from the ids alone, so it need not wait for the plan; stage_plan
    /// on `stream` makes the same derivation and writes the live table and the kinds (before the ring reads
    /// them); stage_join makes `stream` wait for the copy. The plan, the ring, the card-resident product, the
    /// mixer and the shared expert run on `stream` beside the copy; only the staged product waits for it.
    void stage_plan(int l, const int32_t* ids, int rows, cudaStream_t stream);
    void stage_copy(int l, const int32_t* ids, int rows, cudaStream_t stream);
    void stage_join(cudaStream_t stream);
    /// The expert slots on the card (0: every expert is computed by the CPU).
    int64_t card_slots() const;
    /// The VRAM tier in `room` bytes of the card (the session's buffers are allocated), filled from the profile; up to
    /// `elastic` of them can be taken back (fit_card).
    bool open_card(uint64_t room, uint64_t elastic, std::string& err);
    /// The tier within `room` bytes, between requests or windows: its last slots given back to the driver, their experts
    /// with the CPU, or backed again and their own experts read back into them. What is on the card follows `room` alone.
    bool fit_card(uint64_t room, std::string& err);
    /// The slots left once all of open_card's `elastic` is taken.
    int64_t least_slots() const;
    /// The prompt path's loan: n_expert slots' addresses (empty: the tier has fewer slots). Their experts leave the
    /// tables (on `stream`) until give_back, which reads them back into the slots once `stream` is through the loan.
    std::vector<unsigned long long> lend(cudaStream_t stream, std::string& err);
    bool give_back(cudaStream_t stream, std::string& err);
    /// --expert-profile-save: what this run routed, ranked after the tier's experts (rank_learned_profile).
    void save_profile(const char* why);

    /// Before a window: the last window's choices counted, the tables written again (on `stream`) when the placement
    /// moved. The doorbell's thread spins from here.
    bool begin_window(cudaStream_t stream, std::string& err);
    /// After layer l's router: the rows and choices of the pairs off the card to the host (`x` the experts' latent input
    /// rows).
    void ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    /// After layer l's router, in every window: its choices into layer l's log from row `at` (a draft step's row in the
    /// MTP layer's; 0 for the model's layers), what begin_window counts.
    void log(int l, int at, int rows, const int32_t* ids, cudaStream_t stream);
    /// After the card's own pairs: the host's rows of layer l into `out` (row r * k + slot).
    void merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// At the window's end (before its sync): the choices' log to the host, for the next begin_window: the model's layers'
    /// `rows` rows and the MTP layer's first `drafts` rows (the draft steps logged since the last window).
    void end_window(int rows, int drafts, cudaStream_t stream);
    /// Whether the doorbell's thread hit an error: the bell is aborted for good.
    bool failed(std::string& err) const;

    /// The pairs looked up so far, those the card computed and those the CPU did. `lookups` counts the staged
    /// pairs with the card's (the card computed them, from staging); `stage_pairs` is their number alone.
    int64_t lookups() const;
    int64_t card_pairs() const;
    int64_t cpu_pairs() const;
    int64_t stage_pairs() const;
    kernels::cpu::ExpertPool* pool() const;
    /// The CPU side's time and reads so far (differences of two give a stretch's).
    struct Clock {
        double read_ms = 0, pool_ms = 0, file_mb = 0;
        int64_t visits = 0, file_blobs = 0, ram_blobs = 0;
        // the pool's visits with a major fault during them against those without: visits, wall ms, pairs, faults
        int64_t fault_visits = 0, fault_pairs = 0, clean_pairs = 0, faults = 0;
        double fault_ms = 0, clean_ms = 0;
    };
    Clock clock() const;
    /// The pack's experts (the prompt path's staging reads them).
    core::FileExpertSource& source();

private:
    struct Impl;
    Experts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
