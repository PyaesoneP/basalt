// src/models/qwen4exp/next/calc/settings.cpp - see settings.hpp.
#include "models/qwen4exp/next/calc/settings.hpp"

#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "next/data/memory.hpp"

#include <algorithm>

namespace basalt::qwen4exp {
namespace {

std::string refusal(const Flags& f) {
    if (!f.kv.empty() && f.kv != "fp16" && f.kv != "int8") return "--kv " + f.kv + ": this model's caches are fp16 (the default) or int8";
    if (f.kv_resident != 0) return "--kv-resident: this model's caches stay whole on the card";
    if (f.read_ahead && f.direct_cache == 0) return "--read-ahead gpu reads into the application cache: it needs --direct-cache-gib";
    if ((f.vision || f.vision_external) && f.prefill_chunk == 0) return "--prefill-chunk 0 reads prompts in windows, which take no pictures";
    if (f.max_context < 1024 || f.max_context > INT32_MAX - 8) return "--max-context " + std::to_string(f.max_context) + " is outside 1,024 .. 2^31";
    return {};
}

}  // namespace

std::vector<next::Option> own_options() {
    using O = next::Options;
    return {
        {"--kv", &O::kv, "fp16|int8", "how the attention rows are kept (default fp16)"},
        {"--mtp-window", &O::mtp_window, "N", "the positions before its own a draft attends to (default 32768, 0 = all)", 0, 1ull << 40},
        {"--prefill-chunk", &O::prefill_chunk, "N", "the rows of a prompt chunk at most (default -1: chosen; 0: prompts read in windows)", -1, 32768},
        {"--prefill-layer-major", &O::prefill_layer_major, "N", "read a prompt in groups of up to N rows, each layer by layer, so a layer's\n"
                                                                "experts are read once a group (default 32768, 0 = a chunk at a time)"},
        {"--short-read", &O::short_read, "N", "read up to N rows in windows (default 64)"},
        {"--read-ahead", &O::read_ahead, "off|gpu", "with --direct-cache-gib: while the CPU computes a layer's experts, a guess made on the\n"
                                                    "GPU at those a later layer wants is read into that cache (default off)"},
    };
}

Settings read_flags(const Flags& f, const Spec& s) {
    constexpr int kLookedUp = 2;   // rows a repeat in the text may add to the drafter's: it costs no draft time
    Settings set;
    set.refusal = refusal(f);
    set.context = f.max_context;
    set.rope.freq_base = s.rope_base, set.rope.orig_ctx = (double) s.context;
    set.kv = f.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp16;
    if (f.spec >= 2) {
        const int rows = std::min(f.spec, bk::kVerifyMaxT);
        set.drafts = s.draft_experts > 0 ? rows - 1 : 0;
        set.rows = f.suffix_draft > 0 ? std::min(rows + kLookedUp, bk::kVerifyMaxT) : rows;
    }
    set.draft_reach = f.mtp_window > 0 ? std::min(f.mtp_window, f.max_context) : f.max_context;
    set.expert_slots = std::max<int64_t>(f.expert_cache, 0);
    set.ram_budget = f.resident_budget, set.ram_fits = f.resident_fits;
    set.reserve = (uint64_t) std::max<int64_t>(f.reserve_mib, 0) * next::kMiB;
    set.read_ahead = f.read_ahead;
    set.read_rows = (int) f.prefill_chunk, set.read_group = f.prefill_layer_major, set.short_read = f.short_read;
    set.pictures = f.vision || f.vision_external, set.tower = f.vision;
    return set;
}

}  // namespace basalt::qwen4exp
