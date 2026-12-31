// src/models/qwen4exp/next/act/entry.cpp - the Qwen4 family as the program starts it.
#include "basalt/platform/file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen4exp/next/act/session.hpp"
#include "models/qwen4exp/next/calc/settings.hpp"
#include "models/qwen4exp/next/calc/steering.hpp"

namespace basalt::qwen4exp {
namespace {

next::ModelTraits traits() {
    next::ModelTraits t;
    t.spec = kDraftedRows, t.drafter = "mtp/dense.index", t.max_slots = 8;
    t.quality_flags = "--spec 5 --adapt-swaps 0", t.quality_window = 0;   // (experts that stay where they are)
    t.arch = "qwen4exp";
    t.eos = {"<|endoftext|>", "<|im_end|>"}, t.turn = "<|im_start|>", t.reply_role = "assistant";
    t.image_pad = "<|image_pad|>", t.video_pad = "<|video_pad|>", t.call_open = "<tool_call>", t.call_close = "</tool_call>";
    t.tool_form = program::qwen_tool_form();
    t.pretokenizers = {{"qwen35", program::tokenizer::pretok_qwen35}, {"qwen4", program::tokenizer::pretok_qwen35, true}};
    t.options = own_options();
    return t;
}

Flags flags_of(const next::Options& o) {
    Flags f;
    f.max_context = o.max_context, f.kv = o.kv, f.kv_resident = o.kv_resident, f.spec = (int) o.spec, f.suffix_draft = (int) o.suffix_draft;
    f.mtp_window = o.mtp_window, f.mtp_max_t = (int) o.mtp_max_t, f.expert_cache = o.expert_cache, f.reserve_mib = o.vram_reserve_mib;
    f.resident_budget = (uint64_t) (o.resident_budget_gib * (double) next::kGiB);
    f.resident_fits = !o.has("--resident-budget-gib");
    f.rope = {o.rope_scaling, o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor, o.yarn_attn_factor,
              o.yarn_beta_fast, o.yarn_beta_slow};
    f.adapt_every = (int) o.adapt_every, f.adapt_swaps = (int) o.adapt_swaps, f.adapt_decay = (float) o.adapt_decay;
    f.prefill = o.prefill, f.prefill_layer_major = o.prefill_layer_major, f.short_read = o.short_read;
    f.prompt_cache_every = o.prompt_cache_every, f.ngrams = {o.ple_io == "ram", o.ple_row_cache, (int) o.ple_inflight};
    f.direct_cache = (uint64_t) (o.direct_cache_gib * (double) next::kGiB), f.read_ahead = o.read_ahead == "gpu";
    f.vision = o.vision, f.vision_external = o.vision_external;
    f.steering = steering_flags(o);
    f.routes = {(float) o.route_prior, (int) o.route_tail_skip, (float) o.route_skip_uncached};
    return f;
}

std::unique_ptr<next::Engine> open(const next::Options& o) {
    auto model = std::make_unique<Model>(o.model, flags_of(o));
    const int layers = (int) model->spec().layers.size(), experts = model->spec().experts;
    const std::string shipped = platform::install_root() + "/data/profiles/" + model->spec().arch + "-" + std::to_string(layers) + "x" +
                                std::to_string(experts) + ".prof";
    next::ExpertStart start = next::expert_start(o, "basalt qwen4exp", layers, experts, shipped);
    return std::make_unique<Session>(std::move(model), std::move(start));
}

}  // namespace

next::ModelEntry model_entry() { return {traits(), open}; }

}  // namespace basalt::qwen4exp
