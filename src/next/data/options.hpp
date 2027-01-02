// src/next/data/options.hpp - what a start was asked for.
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "basalt/program/defaults.hpp"

namespace basalt::next {

struct Options {
    std::string model, tokens, tokens_file;
    int64_t max_new = 16, max_context = basalt::program::kDefaultContext;
    std::string gpu;
    bool help = false, gpu_plan = false, serve = false, stop_eos = false, greedy = false;
    std::string eos_ids;
    uint64_t seed = 0;
    int64_t top_k = 20;
    double top_p = 0.95, temperature = 1;

    // the card and the RAM
    std::string kv;
    int64_t kv_resident = 0, vram_reserve_mib = 700, ram_reserve_mib = 2048;
    int64_t expert_cache = 0;           ///< -1 and 0: what fits
    std::string expert_profile, expert_profile_save;
    int64_t expert_profile_save_every = 10;
    double resident_budget_gib = 0, direct_cache_gib = 0;
    int64_t adapt_every = 1, adapt_swaps = 8;
    double adapt_decay = 0.85;
    int64_t pool_workers = 0;
    std::string pool_affinity = "auto";

    // prompts and windows
    int64_t spec = -1, suffix_draft = 3, mtp_window = 32768, mtp_max_t = 0;
    std::string read_ahead = "off";
    std::string prefill = "auto";       ///< the rows of a prompt chunk, for a model that takes words for them
    int64_t prefill_chunk = -1, prefill_layer_major = 32768, short_read = 64;
    std::string ple_io = "direct";
    int64_t ple_row_cache = 1 << 20, ple_inflight = 256;

    // positions past the trained ones
    std::string rope_scaling;           ///< empty: as the pack says
    double rope_scale = 0, rope_freq_base = 0, rope_freq_scale = 0, yarn_orig_ctx = 0;   ///< 0: the pack's
    double yarn_ext_factor = -1, yarn_attn_factor = 1, yarn_beta_fast = 32, yarn_beta_slow = 1;

    // serving
    int64_t batch = 0;
    std::string grammar = "off", more_samplers = "off";
    bool vision = false, vision_external = false;
    int64_t image_pad_id = -1, turn_token = -1, tail_role_token = -1;
    int64_t prompt_cache = 6, prompt_cache_root = 2048, prompt_cache_every = 16384, checkpoint_pool_mib = 4096;
    int64_t conversation_cache_mib = 0, conversation_cache_slots = 4, conversation_cache_min_free_mib = 2560,
            conversation_cache_min_tokens = 0, conversation_cache_disk_mib = 0;
    std::string conversation_cache_dir;
    std::string ppl_base, ppl_out;
    std::string draft_log;
    bool diag_logit_hash = false;

    std::set<std::string> given;   ///< the options on the command line

    std::vector<std::string> control_vectors, control_vectors_scaled, control_vector_layers;
    std::string cvec_mode = "add", cvec_dir = "per-layer";

    // they change what the model says; 0: off
    double relaxed_drafting = 0, route_prior = 0, route_skip_uncached = 0;
    int64_t route_tail_skip = 0;
    std::string lossy;             ///< those that are on, "--one,--two"

    std::string error;             ///< why the command line is no start
    bool has(const char* name) const { return given.count(name) != 0; }
};

/// An option as the command line and the help have it.
struct Option {
    const char* name;                     ///< "--max-new"
    std::variant<bool Options::*, int64_t Options::*, uint64_t Options::*, double Options::*, std::string Options::*, std::vector<std::string> Options::*> to;
    const char* value;                    ///< its value in the help, "a|b" for one of these words, "[N]" for one that may be left out; "" for a
                                          ///< switch; a list's may be several: "A B"
    const char* help;
    double least = 0, most = 1ull << 53;  ///< a number's range
    double left_out = 0;                  ///< a "[N]" without its value
    const char* lossy = "";               ///< what the option does to the replies, when they are no longer the model's own
};

}  // namespace basalt::next
