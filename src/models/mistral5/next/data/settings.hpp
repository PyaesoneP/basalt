// src/models/mistral5/next/data/settings.hpp - the flags a start is given, and the settings they come to for a pack.
#pragma once

#include "models/mistral5/next/data/spec.hpp"

#include <string>

namespace basalt::mistral5 {

struct Flags {
    int64_t max_context = 0;
    std::string kv;                    ///< --kv
    int64_t kv_resident = 0;           ///< --kv-resident
    int spec = 0;                      ///< --spec
    int prefill_chunk = -1;            ///< --prefill-chunk
    int64_t prefill_layer_major = 0;   ///< --prefill-layer-major
    int64_t expert_cache = 0;          ///< --expert-cache
    uint64_t resident_budget = 0;      ///< --resident-budget-gib, in bytes
    int64_t reserve_mib = 0;           ///< --vram-reserve-mib
    bool vision = false, vision_external = false;
};

struct Settings {
    int64_t context = 0;
    KvFmt kv = KvFmt::Fp8;
    int64_t kv_on_card = 0;      ///< the positions whose attention rows are on the card, the first ones
    int drafts = 0;              ///< the drafter's steps at most (0: no drafter)
    int read_rows = 0;           ///< a prompt chunk's rows (0: prompts are read in windows)
    int64_t read_group = 0;      ///< the rows a prompt read takes block by block
    int64_t expert_slots = 0;    ///< the VRAM tier's at most (0: what fits)
    uint64_t ram_budget = 0;     ///< the RAM copy of experts
    uint64_t reserve = 0;        ///< left free on the card
    bool vision = false;
    std::string refusal;         ///< why the pack does not run with these flags
};

}  // namespace basalt::mistral5
