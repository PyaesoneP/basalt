// src/models/mistral5/next/calc/settings.cpp - see settings.hpp.
#include "models/mistral5/next/calc/settings.hpp"

#include "models/mistral5/next/data/buffers.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>

namespace basalt::mistral5 {
namespace {

std::string refusal(const Flags& f, const Spec& s) {
    if (!f.kv.empty() && f.kv != "fp8" && f.kv != "int8")
        return "--kv " + f.kv + ": mistral5 keeps its sparse attention's rows as fp8 (the default) or int8";
    if (f.kv_resident < 0) return "--kv-resident must be >= 0";
    if (f.max_context < 1024 || (s.context > 0 && f.max_context > s.context))
        return "--max-context " + std::to_string(f.max_context) + " is outside 1,024 .. " + std::to_string(s.context);
    if (f.vision && s.vision.layers == 0) return "mistral5: this pack holds no vision tower (start without --vision)";
    if (f.vision_external) return "mistral5: --vision-external's encoder is another model's: use --vision";
    return {};
}

}  // namespace

std::vector<next::Option> own_options() {
    using O = next::Options;
    return {
        {"--kv", &O::kv, "FORMAT", "how the attention rows are kept: fp8 (default) or int8"},
        {"--prefill-chunk", &O::prefill_chunk, "N", "the rows of a prompt chunk (default -1: chosen; 0: prompts read in windows)", -1, 32768},
        {"--prefill-layer-major", &O::prefill_layer_major, "N", "read a prompt in groups of up to N rows, each layer by layer, so a layer's\n"
                                                                "experts are copied once per group (default 32768)", 0, 1ull << 40},
    };
}

Settings read_flags(const Flags& f, const Spec& s) {
    constexpr int kChunk = 512;   // a read waits on the pack's reads, not on the chunk's width: the VRAM tier takes the rest
    Settings set;
    set.refusal = refusal(f, s);
    set.context = f.max_context;
    set.kv = f.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    set.kv_on_card = f.kv_resident > 0 ? std::min(f.kv_resident, f.max_context) : f.max_context;
    set.drafts = s.mtp_layers > 0 && f.spec >= 2 ? std::min({f.spec - 1, s.mtp_depth, kMaxDrafts}) : 0;
    set.read_rows = f.prefill_chunk < 0 ? kChunk : (int) next::round_up((uint64_t) f.prefill_chunk, 128);
    set.read_group = f.prefill_layer_major;
    set.expert_slots = f.expert_cache;
    set.ram_budget = f.resident_budget;
    set.reserve = (uint64_t) std::max<int64_t>(f.reserve_mib, 0) * next::kMiB;
    set.vision = f.vision;
    return set;
}

}  // namespace basalt::mistral5
