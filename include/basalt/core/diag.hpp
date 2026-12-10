// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <string>

namespace basalt::core {

struct Diag {
    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    bool main_card_bits = false;   ///< --diag-main-card-bits: a stage on another card computes the main card's bits (its cuBLAS algorithms, the SM count its kernels plan by): the bitwise A/B of a peer or a split against one card
    bool decode_events = false;   ///< --decode-events: GPU time per window's verify, commit and draft and the idle gap, at the request's end
    bool logit_hash = false;      ///< --diag-logit-hash: a hash of each accepted row's head logits on stderr (tools/gpu_identity.py --logits)
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

}  // namespace basalt::core
