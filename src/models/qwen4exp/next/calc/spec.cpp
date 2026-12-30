// src/models/qwen4exp/next/calc/spec.cpp - see spec.hpp.
#include "models/qwen4exp/next/calc/spec.hpp"

#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/exl3_native.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/rope_scaling.hpp"
#include "models/qwen4exp/shape_meta.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace basalt::qwen4exp {
namespace {

using core::Json;
namespace x3 = bk::exl3n;

bool ends_with(const std::string& s, const std::string& tail) { return s.ends_with(tail); }

/// The type a drafter's index names: f32, f16, bf16, q8_0 or exl3_<type>; -1 for another.
int draft_type(const std::string& kind) {
    if (kind == "f32") return kTypeF32;
    if (kind == "f16") return kTypeF16;
    if (kind == "bf16") return kTypeBf16;
    if (kind == "q8_0") return 8;
    if (kind.rfind("exl3_", 0) != 0) return -1;
    const int type = std::atoi(kind.c_str() + 5);
    return x3::is_type(type) ? type : -1;
}

/// The source tensors. An EXL3 matrix is its trellis and two scale vectors, joined on the card.
std::string read_tensors(const Json& list, uint64_t at, std::map<std::string, Tensor>& to) {
    const auto number = [](const Json& j, const char* key) { const Json* v = j.get(key); return v ? v->u64() : 0; };
    for (const auto& [name, j] : list.members) {
        const Json* const shape = j.get("shape");
        if (j.get("offset") == nullptr || shape == nullptr || shape->items.empty()) return "tensor " + name + " has no place in the file";
        Tensor t;
        t.type = (int) number(j, "type_id");
        t.cols = shape->items[0].i64(), t.rows = 1;
        for (size_t d = 1; d < shape->items.size(); ++d) t.rows *= shape->items[d].i64();
        t.pieces = {{at + number(j, "offset"), number(j, "bytes"), 0}};
        to.emplace(name, std::move(t));
    }
    for (auto& [name, t] : to) {
        if (!x3::is_type(t.type) || !ends_with(name, ".weight")) continue;
        const std::string stem = name.substr(0, name.size() - 7);
        const auto in = to.find(stem + ".exl3_suh"), out = to.find(stem + ".exl3_svh");
        if (in == to.end() || out == to.end() || in->second.type != kTypeF16 || out->second.type != kTypeF16 ||
            in->second.cols != t.cols || out->second.cols != t.rows)
            return name + ": an EXL3 matrix without its two scale vectors";
        const x3::BlobLayout lay = x3::blob_layout(t.type, t.cols, t.rows);
        t.pieces.push_back({in->second.pieces[0].offset, in->second.pieces[0].bytes, lay.suh});
        t.pieces.push_back({out->second.pieces[0].offset, out->second.pieces[0].bytes, lay.svh});
    }
    return {};
}

/// The drafter's tensors, named under "mtp.", and the form of its experts.
std::string read_drafter(const PackParts& parts, Pack& p) {
    Spec& s = p.spec;
    s.draft_blob = bk::cpu::q2_blob_bytes(s.width, s.ff);
    std::istringstream lines(parts.draft_index);
    for (std::string line; std::getline(lines, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        std::string name, kind;
        Tensor t;
        uint64_t offset = 0, bytes = 0;
        if (!(f >> name >> kind >> t.rows >> t.cols >> offset >> bytes)) return "the drafter's index: bad line '" + line + "'";
        t.type = draft_type(kind);
        if (t.type < 0) return "the drafter's " + name + " is in a form this engine does not read (" + kind + ")";
        if (name == "experts") {
            if (!x3::is_type(t.type) || t.rows != s.ff || t.cols != s.width) return "the drafter's experts are in a form this engine does not read";
            s.draft_expert_type = t.type, s.draft_blob = bytes;
            continue;
        }
        t.pieces = {{parts.draft_at + offset, bytes, 0}};
        p.tensors["mtp." + name] = std::move(t);
    }
    s.draft_experts = (int) std::min<uint64_t>(parts.draft_experts_bytes / s.draft_blob, (uint64_t) s.experts);
    if (s.draft_experts == 0) return "the drafter has no experts";
    p.draft_experts_at = parts.draft_experts_at;
    return {};
}

void read_widths(const Json& kv, Spec& s) {
    const Shape& shape = models::qwen4exp::kShapes[s.shape];
    const auto number = [&](const char* key) { const Json* j = kv.get(s.arch + "." + key); return j ? j->i64() : 0; };
    s.width = shape.embd, s.heads = shape.heads, s.delta_heads = shape.gdn_v, s.ff = shape.ff, s.rank = shape.lr, s.used = shape.k;
    s.experts = (int) number("expert_count");
    s.context = number("context_length");
    const auto real = [&](const char* key, double without) { const Json* j = kv.get(s.arch + key); return j ? j->num() : without; };
    s.rope_base = real(".rope.freq_base", bk::RopeScaling{}.freq_base);
    s.rope_factor = real(".rope.scaling.factor", 0), s.rope_trained = real(".rope.scaling.original_context_length", 0);
    if (const Json* const type = kv.get(s.arch + ".rope.scaling.type")) s.rope_scaling = type->s;
    for (int l = 0; l < shape.layers; ++l) {
        const bool attention = l % 4 == 3;
        s.layers.push_back({attention ? Mixer::Attention : Mixer::DeltaNet, attention ? s.attn_layers++ : s.delta_layers++, l == 1});
    }
}

}  // namespace

uint64_t matrix_bytes(int type, int64_t rows, int64_t cols) {
    if (is_plain16(type)) return (uint64_t) (rows * cols) * 2;
    if (type == kTypeF32) return (uint64_t) (rows * cols) * 4;
    if (x3::is_type(type)) return x3::blob_layout(type, cols, rows).bytes;
    return bk::native_mmvq_supported(type) ? bk::native_mmvq_weight_bytes(type, (int) cols, (int) rows) : 0;
}

Pack read_pack(const PackParts& parts) {
    Pack p;
    Spec& s = p.spec;
    const auto fail = [&](const std::string& why) {
        p.error = why;
        return p;
    };
    const Json *kv = parts.meta.get("gguf_kv"), *tensors = parts.meta.get("tensors");
    if (!kv || !kv->is_object() || !tensors || !tensors->is_object()) return fail("meta has no gguf_kv / tensors");
    std::string why;
    s.shape = models::qwen4exp::shape_of_meta(*kv, why);
    if (s.shape < 0) return fail(why);
    s.arch = models::qwen4exp::meta_arch(*kv);
    read_widths(*kv, s);
    if (why = read_tensors(*tensors, parts.tensors_at, p.tensors); !why.empty()) return fail(why);
    const auto head = p.tensors.find("output.weight");
    if (head == p.tensors.end()) return fail("output.weight is missing");
    s.vocab = (int) head->second.rows;
    const auto router = p.tensors.find("blk.0.ffn_gate_inp.weight");
    if (router != p.tensors.end() && is_plain16(router->second.type)) s.plain = router->second.type;
    if (!parts.experts.native || parts.experts.fmt.size() != s.layers.size() || parts.experts.n_expert != s.experts)
        return fail("experts.layout does not describe this model's experts");
    s.expert_fmt = parts.experts.fmt, s.max_blob = parts.experts.max_blob;
    for (const core::Hc8Entry& e : parts.mixes)
        p.mixes[std::string(e.name, strnlen(e.name, sizeof e.name))] = {(int) e.rows, (int) e.cols, parts.mixes_at + e.offset, e.bytes};
    if (!parts.draft_index.empty()) why = read_drafter(parts, p);
    return fail(why);   // (empty: the pack is whole)
}

}  // namespace basalt::qwen4exp
