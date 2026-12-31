// src/models/qwen4exp/next/calc/settings.cpp - see settings.hpp.
#include "models/qwen4exp/next/calc/settings.hpp"

#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "models/qwen4exp/next/calc/read_sizes.hpp"
#include "next/data/memory.hpp"

#include <algorithm>
#include <charconv>

namespace basalt::qwen4exp {
namespace {

struct NamedForm {
    std::string_view name;
    KvForm form;
};
constexpr NamedForm kForms[] = {{"fp16", {}},
                                {"int8", {RowFmt::Int8, RowFmt::Int8}},
                                {"q4_0", {RowFmt::Q4_0, RowFmt::Q4_0}},
                                {"nvfp4", {RowFmt::Nvfp4, RowFmt::Nvfp4}},
                                {"k8v4", {RowFmt::Int8, RowFmt::Q4_0}},
                                {"q4", {RowFmt::Q4_0, RowFmt::Q4_0}}};
const NamedForm* form_named(std::string_view name) {
    const auto* const f = std::ranges::find(kForms, name.empty() ? "fp16" : name, &NamedForm::name);
    return f == std::end(kForms) ? nullptr : f;
}

struct ChunkRows {
    int rows = -2;   // as Settings::read_rows; -2: no such value
    int64_t most = kMostReadRows;
};
ChunkRows chunk_rows(const std::string& text) {
    if (text == "auto") return {-1};
    const std::string number = text.starts_with("auto:") ? text.substr(5) : text;
    int64_t n = -1;
    const auto r = std::from_chars(number.data(), number.data() + number.size(), n);
    if (r.ec != std::errc() || r.ptr != number.data() + number.size() || n < 0 || n > kMostReadRows) return {};
    if (number.size() == text.size()) return {(int) n};
    return n > 0 ? ChunkRows{-1, n} : ChunkRows{};
}

std::string refusal(const Flags& f) {
    if (form_named(f.kv) == nullptr) return "--kv " + f.kv + ": this model's caches are fp16 (the default), int8, k8v4, q4_0 or nvfp4";
    if (!f.steering.error.empty()) return f.steering.error;
    if (f.kv_resident < 0) return "--kv-resident must be >= 0";
    if (f.read_ahead && f.direct_cache == 0) return "--read-ahead gpu reads into the application cache: it needs --direct-cache-gib";
    const ChunkRows chunk = chunk_rows(f.prefill);
    if (chunk.rows < -1) return "--prefill " + f.prefill + ": rows, auto, or auto:N for at most N of them (up to " + std::to_string(kMostReadRows) + ")";
    if ((f.vision || f.vision_external) && chunk.rows == 0) return "--prefill 0 reads prompts in windows, which take no pictures";
    if (f.max_context < 1024 || f.max_context > INT32_MAX - 8) return "--max-context " + std::to_string(f.max_context) + " is outside 1,024 .. 2^31";
    return {};
}

/// A flag goes before what the pack says, and that before the kernels' own. Without scaling the rotation is the trained one.
bk::RopeScaling rope_of(const RopeFlags& f, const Spec& s) {
    using Type = bk::RopeScalingType;
    const auto first_of = [](double flag, double pack, double without) { return flag > 0 ? flag : pack > 0 ? pack : without; };
    const std::string& type = f.type.empty() ? s.rope_scaling : f.type;
    bk::RopeScaling r;
    r.type = type == "linear" ? Type::Linear : type == "yarn" ? Type::YaRN : Type::None;
    r.freq_base = first_of(f.freq_base, s.rope_base, r.freq_base);
    r.orig_ctx = first_of(f.trained, s.rope_trained, (double) s.context);
    if (r.type == Type::None) return r;
    r.factor = first_of(f.scale, s.rope_factor, 1), r.freq_scale_in = f.freq_scale;
    r.ext_factor = f.ext_factor >= 0 ? f.ext_factor : r.type == Type::YaRN ? 1 : 0;
    r.attn_factor = f.attn_factor, r.beta_fast = f.beta_fast, r.beta_slow = f.beta_slow;
    return r;
}

std::string rope_refusal(const RopeFlags& f, const Spec& s, const bk::RopeScaling& r) {
    const std::string& pack = s.rope_scaling;
    if (f.type.empty() && !pack.empty() && pack != "none" && pack != "linear" && pack != "yarn")
        return "the pack's rope scaling is of type " + pack + ": none, linear or yarn";
    if (f.scale > 0 && f.scale < 1) return "--rope-scale extends the context: 1 or more";
    if (f.freq_base > 0 && f.freq_base <= 1) return "--rope-freq-base: above 1";
    const char* const why = bk::rope_scaling_invalid(r);
    return why == nullptr ? "" : std::string("the rope scaling does not work out: ") + why;
}

}  // namespace

std::vector<next::Option> own_options() {
    using O = next::Options;
    return {
        {"--kv", &O::kv, "FORMAT", "how the attention rows are kept: fp16 (default), int8, k8v4 (8-bit keys, 4-bit values), q4_0 or nvfp4"},
        {"--rope-scaling", &O::rope_scaling, "none|linear|yarn", "extend the positions past the trained ones (default: as the pack says)"},
        {"--rope-scale", &O::rope_scale, "F", "by so much (default the pack's, else 1)", 0, 1e6},
        {"--rope-freq-base", &O::rope_freq_base, "N", "the frequency base (0 = the pack's)", 0, 1e12},
        {"--rope-freq-scale", &O::rope_freq_scale, "F", "what the angles shrink by (0 = 1 / --rope-scale)", 0, 1e6},
        {"--yarn-orig-ctx", &O::yarn_orig_ctx, "N", "the trained positions yarn goes by (0 = the pack's)", 0, 1e12},
        {"--yarn-ext-factor", &O::yarn_ext_factor, "F", "how much of yarn's mix of frequencies (default -1: all of it for yarn)", -1, 1e6},
        {"--yarn-attn-factor", &O::yarn_attn_factor, "F", "an extra scale of the rotated values (default 1)", 1e-6, 1e6},
        {"--yarn-beta-fast", &O::yarn_beta_fast, "F", "where that mix starts (default 32)", 1e-6, 1e6},
        {"--yarn-beta-slow", &O::yarn_beta_slow, "F", "and where it ends (default 1)", 1e-6, 1e6},
        {"--mtp-window", &O::mtp_window, "N", "the positions before its own a draft attends to (default 32768, 0 = all)", 0, 1ull << 40},
        {"--control-vector", &O::control_vectors, "FILE", "a control vector (GGUF) on the streams after each layer; may be given again"},
        {"--control-vector-scaled", &O::control_vectors_scaled, "FILE:SCALE,...", "the same, each times its scale"},
        {"--control-vector-layer-range", &O::control_vector_layers, "FIRST LAST", "the layers it applies to (default: all but the first)"},
        {"--cvec-mode", &O::cvec_mode, "add|project", "add the direction, or take it out of the streams (default add)"},
        {"--cvec-dir", &O::cvec_dir, "per-layer|single:L", "with project: each layer's own direction, or layer L's for all"},
        {"--mtp-max-t", &O::mtp_max_t, "N", "windows of the drafter's own have at most N tokens, those of a repeat in the text up to --spec\n"
                                            "(default 0: --spec for the drafter, two more for a repeat)", 0, 64},
        {"--prefill", &O::prefill, "CHUNK", "the rows of a prompt chunk (0: prompts are read in windows); auto: as many as fit; auto:N: at most N\n"
                                            "of them (default auto)"},
        {"--prefill-layer-major", &O::prefill_layer_major, "N", "read a prompt in groups of up to N rows, each layer by layer, so a layer's\n"
                                                                "experts are read once a group (default 32768, 0 = a chunk at a time)"},
        {"--short-read", &O::short_read, "N", "read up to N rows in windows (default 64)"},
        {"--prompt-cache-every", &O::prompt_cache_every, "N", "also checkpoint every N new tokens of a long prompt (default 16384, 0 = at its turns alone)"},
        {"--ple-io", &O::ple_io, "direct|ram", "the n-gram table's rows are read as asked for, or the whole table is locked in RAM (default direct)"},
        {"--ple-row-cache", &O::ple_row_cache, "N", "rows of it kept, of 90 bytes (default 1048576, 0 = none)"},
        {"--ple-inflight", &O::ple_inflight, "N", "reads of it at once (default 256)", 1, 1024},
        {"--adapt-swaps", &O::adapt_swaps, "N", "experts a round exchanges at most, those windows route lately for those they do not:\n"
                                                "faster, and a reply then depends on the ones before it (default 8, 0 = none)", 0, 4096},
        {"--adapt-every", &O::adapt_every, "N", "a round of it every N windows (default 1)", 1, 1 << 20},
        {"--adapt-decay", &O::adapt_decay, "F", "what a round leaves of the counts it went by, 0 .. 1 (default 0.85)", 0, 1},
        {"--read-ahead", &O::read_ahead, "off|gpu", "with --direct-cache-gib: while the CPU computes a layer's experts, a guess made on the\n"
                                                    "GPU at those a later layer wants is read into that cache (default off)"},
        {"--relaxed-drafting", &O::relaxed_drafting, "[P]", "a drawn reply keeps a draft that its row was at least as likely as P to draw (P alone left out: 0.5);\n"
                                                            "greedy replies, those under a grammar or a bias and tool calls stay exact", 0, 1, 0.5,
         "keeps drafts the model did not draw"},
        {"--route-prior", &O::route_prior, "[LAMBDA]", "a window chooses its experts as if those on the GPU had LAMBDA more log probability (left out: 0.5)", 0, 16, 0.5,
         "chooses other experts"},
        {"--route-tail-skip", &O::route_tail_skip, "[R]", "of a row's experts, those behind the first R count only where the GPU holds them (left out: 9)", 0, 64, 9, "leaves experts out"},
        {"--route-skip-uncached", &O::route_skip_uncached, "W", "an expert with a share below W in all rows of a window counts only where the GPU or the RAM holds it",
         0, 1, 0, "leaves experts out"},
    };
}

std::string_view kv_name(KvForm form) { return std::ranges::find(kForms, form, &NamedForm::form)->name; }

Settings read_flags(const Flags& f, const Spec& s) {
    constexpr int kLookedUp = 2;   // rows a repeat in the text may add to the drafter's: it costs no draft time
    Settings set;
    set.refusal = refusal(f);
    set.context = f.max_context;
    set.kv_on_card = f.kv_resident > 0 ? std::min(f.kv_resident, f.max_context) : f.max_context;
    set.rope = rope_of(f.rope, s);
    if (set.refusal.empty()) set.refusal = rope_refusal(f.rope, s, set.rope);
    if (set.refusal.empty() && f.routes.kept >= s.used)
        set.refusal = "--route-tail-skip " + std::to_string(f.routes.kept) + ": this model routes " + std::to_string(s.used) + " experts a row";
    if (const NamedForm* form = form_named(f.kv)) set.kv = form->form;
    if (const int spec = f.spec >= 0 ? f.spec : s.draft_experts > 0 ? kDraftedRows : 0; spec >= 2) {
        const int rows = std::min(spec, bk::kVerifyMaxT), drafted = f.mtp_max_t > 0 ? std::min(f.mtp_max_t, rows) : rows;
        set.drafts = s.draft_experts > 0 ? drafted - 1 : 0;
        set.rows = f.suffix_draft > 0 && f.mtp_max_t == 0 ? std::min(rows + kLookedUp, bk::kVerifyMaxT) : rows;
    }
    set.draft_reach = f.mtp_window > 0 ? std::min(f.mtp_window, f.max_context) : f.max_context;
    set.expert_slots = std::max<int64_t>(f.expert_cache, 0);
    set.ram_budget = f.resident_budget, set.ram_fits = f.resident_fits;
    set.reserve = (uint64_t) std::max<int64_t>(f.reserve_mib, 0) * next::kMiB;
    set.read_ahead = f.read_ahead;
    if (f.adapt_swaps > 0) set.follow = {f.adapt_every, f.adapt_swaps, f.adapt_decay};
    const ChunkRows chunk = chunk_rows(f.prefill);
    set.read_rows = chunk.rows, set.read_most = chunk.most;
    set.read_group = f.prefill_layer_major, set.short_read = f.short_read, set.keep_every = f.prompt_cache_every;
    set.ngrams = f.ngrams, set.routes = f.routes;
    set.pictures = f.vision || f.vision_external, set.tower = f.vision;
    return set;
}

}  // namespace basalt::qwen4exp
