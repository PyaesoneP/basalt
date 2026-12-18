// src/models/mistral5/experts.hpp - the routed experts: the card's from a device table of blobs, the others computed by the
// CPU pool from the pack (core::FileExpertSource) beside the card's work, handed off through a doorbell in mapped memory
// (upstream's TierExperts, on the fork's expert source and pool).
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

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
/// The tables follow the placement a window late: a window's choices are counted when the next window begins
/// (begin_window), so a window never reads a slot being written.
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
    int64_t card_slots() const { return 0; }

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
    /// The pack's experts (the prompt path's staging reads them).
    core::FileExpertSource& source();

private:
    struct Impl;
    Experts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
