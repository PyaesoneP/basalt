// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <iterator>
#include <string>

namespace basalt::models::qwen4exp {

/// The architecture ids of the family's packs: Flash-Next's, and the Qwen4-35B-A3B pack's (its converter names it
/// qwen4moe).  A pack's keys sit under its own id.
inline constexpr const char* kArchIds[] = {"qwen4exp", "qwen4moe"};

/// The pack's architecture id when it is one of kArchIds, else "".
template <class Meta>   // a GgufFile, a pack's gguf_kv (core::Json), or anything whose get(key) has .s and .u
inline std::string meta_arch(const Meta& g) {
    const auto* a = g.get("general.architecture");
    if (!a) return {};
    for (const char* id : kArchIds)
        if (a->s == id) return a->s;
    return {};
}

/// The value of `<arch>.<key>`, or null.
template <class Meta>
inline const auto* meta_get(const Meta& g, const std::string& arch, const char* key) {
    return g.get(arch + "." + key);
}

/// The index of the shape a pack's widths make, or -1 with `why` naming the widths.  The expert count may be below the
/// shape's (a pruned pack); every other width is the shape's.
template <class Meta>
inline int shape_of_meta(const Meta& g, std::string& why) {
    const std::string arch = meta_arch(g);
    if (arch.empty()) {
        why = "not a qwen4exp-family pack";
        return -1;
    }
    struct Want { const char* key; int Shape::*field; bool at_most; };
    static constexpr Want kWant[] = {
        {"block_count", &Shape::layers, false},            {"embedding_length", &Shape::embd, false},
        {"attention.head_count", &Shape::heads, false},    {"ssm.time_step_rank", &Shape::gdn_v, false},
        {"expert_feed_forward_length", &Shape::ff, false}, {"hyper_connection.low_rank", &Shape::lr, false},
        {"expert_used_count", &Shape::k, false},           {"expert_count", &Shape::ne, true},
    };
    std::string have;
    int64_t v[std::size(kWant)];
    for (size_t i = 0; i < std::size(kWant); ++i) {
        const auto* m = meta_get(g, arch, kWant[i].key);
        if (!m) {
            why = "missing " + arch + "." + kWant[i].key;
            return -1;
        }
        v[i] = (int64_t) m->u;
        have += std::string(have.empty() ? "" : ", ") + kWant[i].key + " " + std::to_string(v[i]);
    }
    for (int s = 0; s < kShapeCount; ++s) {
        bool ok = true;
        for (size_t i = 0; i < std::size(kWant) && ok; ++i) {
            const int64_t w = kShapes[s].*kWant[i].field;
            ok = kWant[i].at_most ? v[i] >= 1 && v[i] <= w : v[i] == w;
        }
        if (ok) return s;
    }
    why = "the widths (" + have + ") are none of the built shapes (shape.hpp)";
    return -1;
}

/// Makes the pack's shape the one the kernels and planners run on.  False (and `err`) when it is none of them.
template <class Meta>
inline bool select_shape(const Meta& g, std::string& err) {
    const int s = shape_of_meta(g, err);
    if (s < 0) return false;
    active_shape_index_ref() = s;
    return true;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* a = g.get("general.architecture");
    if (!a) return "missing general.architecture";
    const std::string arch = meta_arch(g);
    if (arch.empty()) return "architecture is '" + a->s + "', this adapter requires 'qwen4exp' or 'qwen4moe'";
    std::string why;
    if (shape_of_meta(g, why) < 0) return why;
    const core::ModelGeometry def;
    const MetaValue* kv = meta_get(g, arch, "attention.head_count_kv");
    if (!kv) return "missing " + arch + ".attention.head_count_kv";
    if (kv->u != (uint64_t) def.n_head_kv)
        return arch + ".attention.head_count_kv = " + std::to_string(kv->u) + ", expected " + std::to_string(def.n_head_kv);
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    std::string why;
    const int s = shape_of_meta(g, why);
    const Shape& sh = kShapes[s < 0 ? kFlashShape : s];
    model::ModelDesc d;
    const std::string arch = meta_arch(g);
    d.arch = arch.empty() ? "qwen4exp" : arch;
    d.n_layers = sh.layers;
    d.n_embd = sh.embd;
    d.n_expert = sh.ne;
    d.n_expert_used = sh.k;
    d.n_ff_exp = sh.ff;
    d.n_vocab = 248320;
    if (const MetaValue* v = meta_get(g, d.arch, "expert_count")) d.n_expert = (int64_t) v->u;
    if (const MetaValue* v = meta_get(g, d.arch, "expert_used_count")) d.n_expert_used = (int64_t) v->u;
    return d;
}

}  // namespace basalt::models::qwen4exp
