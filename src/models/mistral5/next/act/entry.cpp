// src/models/mistral5/next/act/entry.cpp - Mistral 5 as the program starts it.
#include "basalt/core/expert_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/next/act/session.hpp"
#include "pretok_cased.hpp"

namespace basalt::mistral5 {
namespace {

constexpr const char* kTag = "basalt mistral5";

next::ModelTraits traits() {
    next::ModelTraits t;
    t.arch = "mistral5";
    t.eos = {"</s>"}, t.turn = "[INST]", t.turn_is_users = true, t.image_pad = "[IMG]";
    // a call: [TOOL_CALLS]NAME[ARGS]{json arguments}, each with its own [TOOL_CALLS]
    t.tool_form.call_open = t.tool_form.trigger = "[TOOL_CALLS]", t.tool_form.fn_mid = "[ARGS]", t.tool_form.json_args = true;
    t.reply_form = {"[THINK]", "[/THINK]", true};
    t.pretokenizer = "mistral5", t.whole_pieces = true;
    // the release's Tekken expression: cased letter runs without contractions, digits in groups of three from the run's end
    t.split = [](const char* text, size_t size, std::vector<size_t>& ends) {
        program::tokenizer::pretok_cased(text, size, ends, {false, true});
    };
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

/// The ranking a start places from, what an earlier run learned before the one given; and where this run's goes.
void read_ranking(const next::Options& o, const Spec& s, ExpertsStart& start) {
    int64_t slots = 0;
    uint64_t bytes = 0;
    std::string err;
    const auto read = [&](const std::string& path) {
        if (!core::read_expert_profile(core::FileRange(path), s.expert_layers(), s.experts, start.ranking, slots, err)) return false;
        basalt::log::info(kTag, "expert profile %s: %zu ranked pairs", path.c_str(), start.ranking.size());
        return true;
    };
    start.save_to = o.expert_profile_save;
    if (!start.save_to.empty() && platform::file_size(start.save_to, bytes) && bytes > 0) {
        if (read(start.save_to)) return;
        basalt::log::warn(kTag, "%s not used and not written over (%s): give this model its own --expert-profile-save",
                          start.save_to.c_str(), err.c_str());
        start.save_to.clear(), start.ranking.clear();
    }
    if (!o.expert_profile.empty() && !read(o.expert_profile)) throw next::Failure(err);
}

std::unique_ptr<next::Engine> open(const next::Options& o) {
    auto model = std::make_unique<Model>(o.model, flags_of(o));
    ExpertsStart start;
    std::vector<uint8_t> layout;
    std::string err;
    if (!model->file().read("experts.layout", layout, err)) throw next::Failure(err);
    start.blobs = model->file().range("experts"), start.layout.assign(layout.begin(), layout.end());
    read_ranking(o, model->spec(), start);
    start.direct_cache = (uint64_t) (o.direct_cache_gib * (double) next::kGiB);
    start.pool.workers = (int) o.pool_workers, start.pool.affinity_given = o.has("--pool-affinity");
    if (o.pool_affinity == "p-cores") start.pool.affinity = kernels::cpu::PoolAffinity::PCores;
    if (o.pool_affinity == "all") start.pool.affinity = kernels::cpu::PoolAffinity::All;
    return std::make_unique<Session>(std::move(model), std::move(start));
}

}  // namespace

next::ModelEntry model_entry() { return {traits(), open}; }

}  // namespace basalt::mistral5
