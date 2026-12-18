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

    /// Some expert is (or may be) off the card: windows hand those pairs off.
    bool off_card() const;
    /// Layer l's device table: n_expert blob addresses on the card, 0 off it.
    const unsigned long long* tab(int l) const;
    /// The expert slots on the card (0: every expert is computed by the CPU).
    int64_t card_slots() const;
    /// The VRAM tier in `room` bytes of the card (the session's buffers are allocated), filled from the profile.
    bool open_card(uint64_t room, std::string& err);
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
    /// rows); and the window's choices into the log.
    void ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    /// After the card's own pairs: the host's rows of layer l into `out` (row r * k + slot).
    void merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// At the window's end (before its sync): the choices' log to the host, for the next begin_window.
    void end_window(int rows, cudaStream_t stream);
    /// Whether the doorbell's thread hit an error: the bell is aborted for good.
    bool failed(std::string& err) const;

    /// The pairs looked up so far, those the card computed and those the CPU did.
    int64_t lookups() const;
    int64_t card_pairs() const;
    int64_t cpu_pairs() const;
    kernels::cpu::ExpertPool* pool() const;
    /// The CPU side's time and reads so far (differences of two give a stretch's).
    struct Clock {
        double read_ms = 0, pool_ms = 0, file_mb = 0;
        int64_t visits = 0, file_blobs = 0, ram_blobs = 0;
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
