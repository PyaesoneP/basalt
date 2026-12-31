// src/next/act/expert_start.hpp - what a start's options say of the experts, whatever the model.
#pragma once

#include "next/act/cpu_experts.hpp"
#include "next/data/options.hpp"
#include "next/calc/vram_tier.hpp"

#include <string>

namespace basalt::next {

struct ExpertStart {
    Ranked ranking;            ///< the experts from the most used on, empty without a profile
    std::string save_to;       ///< --expert-profile-save, empty: nothing is saved
    uint64_t direct_cache = 0;   ///< --direct-cache-gib, in bytes
    PoolStart pool;
};
/// The ranking is what an earlier run saved, else the profile given, else the file `shipped` where there is one.
ExpertStart expert_start(const Options& o, const char* tag, int layers, int experts, const std::string& shipped = {});

}  // namespace basalt::next
