// src/models/mistral5/next/act/entry.cpp - Mistral 5 as the program starts it.
#include "models/mistral5/next/act/session.hpp"
#include "models/mistral5/next/calc/settings.hpp"
#include "pretok_cased.hpp"

namespace basalt::mistral5 {
namespace {

next::ModelTraits traits() {
    next::ModelTraits t;
    t.arch = "mistral5";
    t.eos = {"</s>"}, t.turn = "[INST]", t.turn_is_users = true, t.image_pad = "[IMG]";
    // a call: [TOOL_CALLS]NAME[ARGS]{json arguments}, each with its own [TOOL_CALLS]
    t.tool_form.call_open = t.tool_form.trigger = "[TOOL_CALLS]", t.tool_form.fn_mid = "[ARGS]", t.tool_form.json_args = true;
    t.reply_form = {"[THINK]", "[/THINK]", true};
    // the release's Tekken expression: cased letter runs without contractions, digits in groups of three from the run's end
    const auto split = [](const char* text, size_t size, std::vector<size_t>& ends) {
        program::tokenizer::pretok_cased(text, size, ends, {false, true});
    };
    t.pretokenizers = {{"mistral5", split, true}};
    t.options = own_options();
    return t;
}

Flags flags_of(const next::Options& o) {
    Flags f;
    f.max_context = o.max_context, f.kv = o.kv, f.kv_resident = o.kv_resident, f.spec = (int) o.spec;
    f.prefill_chunk = (int) o.prefill_chunk, f.prefill_layer_major = o.prefill_layer_major, f.expert_cache = o.expert_cache;
    f.resident_budget = (uint64_t) (o.resident_budget_gib * (double) next::kGiB), f.reserve_mib = o.vram_reserve_mib;
    f.vision = o.vision, f.vision_external = o.vision_external;
    return f;
}

std::unique_ptr<next::Engine> open(const next::Options& o) {
    auto model = std::make_unique<Model>(o.model, flags_of(o));
    ExpertsStart start;
    std::vector<uint8_t> layout;
    std::string err;
    if (!model->file().read("experts.layout", layout, err)) throw next::Failure(err);
    start.blobs = model->file().range("experts"), start.layout.assign(layout.begin(), layout.end());
    start.options = next::expert_start(o, "basalt mistral5", model->spec().expert_layers(), model->spec().experts);
    return std::make_unique<Session>(std::move(model), std::move(start));
}

}  // namespace

next::ModelEntry model_entry() { return {traits(), open}; }

}  // namespace basalt::mistral5
