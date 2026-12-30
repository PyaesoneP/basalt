// src/models/mistral5/next/data/plan.hpp - the memory a start plans from its settings.
#pragma once

#include "models/mistral5/next/data/buffers.hpp"
#include "models/mistral5/next/data/settings.hpp"

#include <string>

namespace basalt::mistral5 {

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
