// src/models/mistral5/next/data/plan.hpp - the settings a start is given and the memory it plans from them.
#pragma once

#include "models/mistral5/next/data/buffers.hpp"

#include <string>

namespace basalt::mistral5 {

struct Settings {
    int64_t context = 32768;           ///< --max-context
    KvFmt kv = KvFmt::Fp8;             ///< --kv
    int64_t kv_on_card = 0;            ///< --kv-resident: the positions whose rows are on the card, the first ones
    int drafts = 0;                    ///< --spec less one, as the pack's drafter allows
    int read_rows = 0;                 ///< a prompt chunk's rows (0: prompts are read in windows)
    int64_t read_group = 0;            ///< --prefill-layer-major
    int64_t expert_slots = 0;          ///< --expert-cache (0: what fits)
    uint64_t ram_budget = 0;           ///< --resident-budget-gib
    uint64_t reserve = 0;              ///< --vram-reserve-mib: left free on the card
};

enum class ReadPlace { None, Own, InHead };

/// The card's memory beside the weights. `refusal` says why the settings do not fit.
struct MemoryPlan {
    uint64_t work_bytes = 0;           ///< the window's scratch, the conversation's state and the drafter's
    uint64_t read_bytes = 0;
    ReadPlace read = ReadPlace::None;
    int staging_slots = 0;
    std::string refusal;
};

/// The VRAM experts' slots: how many there are, and how many stay once the caches cover the whole context.
struct TierPlan {
    int64_t slots = 0, least = 0;
};

}  // namespace basalt::mistral5
