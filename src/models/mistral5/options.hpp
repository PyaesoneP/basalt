// src/models/mistral5/options.hpp - Mistral 5's flags beside the common ones.
#pragma once

#include "basalt/program/options.hpp"

namespace basalt::models::mistral5 {

struct Options : program::CommonOptions {
    /// --prefill-chunk N: the rows of a prompt chunk (0: prompts read in decode windows; -1: as wide as the card fits,
    /// at most kMaxChunk).
    int prefill_chunk = -1;
    /// --prefill-layer-major N: a prompt read in groups of up to N rows, each block by block (prompt.hpp).
    int64_t prefill_layer_major = 32768;
    /// --expert-profile-save FILE: the routing this run saw, ranked as a profile (core::rank_learned_profile) at the
    /// end; a later start with it places from it when it exists (before --expert-profile).
    std::string expert_profile_save;
};

}  // namespace basalt::models::mistral5
