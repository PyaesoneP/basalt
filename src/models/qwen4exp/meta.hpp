// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/shape_meta.hpp"

#include <string>

namespace basalt::models::qwen4exp {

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
