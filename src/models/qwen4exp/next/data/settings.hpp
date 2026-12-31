// src/models/qwen4exp/next/data/settings.hpp - the flags a start is given, and the settings they come to for a pack.
#pragma once

#include "basalt/kernels/rope_scaling.hpp"
#include "models/qwen4exp/next/data/spec.hpp"
#include "models/qwen4exp/next/data/steering.hpp"
#include "next/data/vram_tier.hpp"

#include <string>

namespace basalt::qwen4exp {

/// How a cache keeps a position's keys or its values.
enum class RowFmt : uint8_t { Fp16, Int8, Q4_0, Nvfp4 };
struct KvForm {
    RowFmt keys = RowFmt::Fp16, values = RowFmt::Fp16;
    bool operator==(const KvForm&) const = default;
};

/// What a window's routing changes to need fewer experts that are not on the card; 0: nothing.
struct RouteChanges {
    float prior = 0;           ///< an expert on the card is chosen as if its log probability were this much higher
    int kept = 0;              ///< of a row's experts, those behind the first `kept` are left out unless the card holds them
    float least = 0;           ///< and those with a smaller share where the RAM does not hold them either
    bool leave_out() const { return kept > 0 || least > 0; }
};

/// How the n-gram table's rows come from the drive.
struct NgramReads {
    bool in_ram = false;       ///< the whole table is locked in RAM at the start
    int64_t cached = 0;        ///< rows kept
    int inflight = 1;          ///< reads at once
};

/// The --rope-* and --yarn-* flags; 0 (and an ext_factor below 0): not given.
struct RopeFlags {
    std::string type;
    double scale = 0, freq_base = 0, freq_scale = 0, trained = 0, ext_factor = -1, attn_factor = 1, beta_fast = 32, beta_slow = 1;
};

/// The rows of a window at most where --spec says nothing and the pack has a drafter.
constexpr int kDraftedRows = 8;

struct Flags {
    int64_t max_context = 0;
    std::string kv;                    ///< --kv
    int64_t kv_resident = 0;           ///< --kv-resident
    RopeFlags rope;
    int spec = 0;                      ///< --spec (below 0: not given)
    int suffix_draft = 0;              ///< --suffix-draft
    int64_t mtp_window = 0;            ///< --mtp-window
    int mtp_max_t = 0;                 ///< --mtp-max-t
    int64_t expert_cache = 0;          ///< --expert-cache
    uint64_t resident_budget = 0;      ///< --resident-budget-gib, in bytes
    bool resident_fits = false;        ///< it was not given: what fits
    int64_t reserve_mib = 0;           ///< --vram-reserve-mib
    bool read_ahead = false;           ///< --read-ahead gpu
    uint64_t direct_cache = 0;         ///< --direct-cache-gib, in bytes
    int adapt_every = 0;               ///< --adapt-every
    int adapt_swaps = 0;               ///< --adapt-swaps
    float adapt_decay = 0;             ///< --adapt-decay
    std::string prefill = "auto";      ///< --prefill
    int64_t prefill_layer_major = 0;   ///< --prefill-layer-major
    int64_t short_read = 0;            ///< --short-read
    int64_t prompt_cache_every = 0;    ///< --prompt-cache-every
    NgramReads ngrams;                 ///< --ple-*
    SteeringFlags steering;            ///< --control-vector*, --cvec-*
    RouteChanges routes;               ///< --route-prior, --route-tail-skip, --route-skip-uncached
    bool vision = false;               ///< --vision
    bool vision_external = false;      ///< --vision-external
};

struct Settings {
    int64_t context = 0;
    KvForm kv;
    int64_t kv_on_card = 0;      ///< the positions whose attention rows are on the card, the first ones; the others' are in RAM
    bk::RopeScaling rope;
    int drafts = 0;              ///< the drafter's steps at most (0: no drafter)
    int rows = 1;                ///< a window's at most: the last token and what the drafter or a repeat in the text adds
    int64_t draft_reach = 0;     ///< positions before its own a draft attends to
    int64_t expert_slots = 0;    ///< the VRAM tier's at most (0: what fits)
    uint64_t ram_budget = 0;     ///< the RAM copy of experts
    bool ram_fits = false;       ///< it takes what fits instead
    uint64_t reserve = 0;        ///< left free on the card
    next::Following follow;      ///< the VRAM tier what windows route
    bool read_ahead = false;     ///< the experts later layers will likely want are read from the drive ahead of them
    int read_rows = -1;          ///< a prompt chunk's (-1: chosen for each prompt, 0: prompts are read in windows)
    int64_t read_most = 0;       ///< a chosen chunk's at most
    int64_t read_group = 0;      ///< rows read together layer by layer at most
    int64_t short_read = 0;      ///< up to so many rows are read in windows
    int64_t keep_every = 0;      ///< rows of a prompt after which its state is kept, besides at its turns (0: there alone)
    NgramReads ngrams;
    RouteChanges routes;
    bool pictures = false;       ///< prompts may hold pictures: positions go through a table
    bool tower = false;          ///< and are encoded here
    std::string refusal;         ///< why the pack does not run with these flags
};

}  // namespace basalt::qwen4exp
