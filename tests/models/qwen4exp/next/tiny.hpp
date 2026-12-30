// tests/models/qwen4exp/next/tiny.hpp - a pack's metadata, tensor table and drafter index in one of the family's shapes, for
// the tests. No tensor has bytes.
#pragma once

#include "basalt/kernels/exl3_native.hpp"
#include "models/qwen4exp/next/calc/spec.hpp"
#include "models/qwen4exp/next/calc/weights.hpp"

#include <map>
#include <string>

namespace basalt::qwen4exp::tiny {

constexpr int kX3 = 172;   ///< an EXL3 type for its products

/// The forms of a pack's matrices: the products', the ones its readers take in 16 bits, the head's and the embedding's, and
/// that of the shared expert's down matrix, whose rows are short of whole blocks in some.
struct Forms {
    int products = kX3, plain = kTypeF16, head = kX3, embedding = kTypeBf16, down = kX3;
};

inline std::map<std::string, std::string> keys(const Shape& s = models::qwen4exp::kFlash) {
    const auto n = [](int v) { return std::to_string(v); };
    return {{"block_count", n(s.layers)}, {"embedding_length", n(s.embd)}, {"attention.head_count", n(s.heads)}, {"ssm.time_step_rank", n(s.gdn_v)},
            {"expert_feed_forward_length", n(s.ff)}, {"hyper_connection.low_rank", n(s.lr)}, {"expert_used_count", n(s.k)},
            {"expert_count", n(s.ne)}, {"context_length", "262144"}};
}

inline bk::cpu::ExpertLayout experts(int layers = 48) {
    bk::cpu::ExpertLayout l;
    l.native = true, l.n_layers = layers, l.n_expert = 512;
    for (int i = 0; i < layers; ++i) {
        bk::cpu::NativeFmt f;
        f.bytes = i % 2 ? 2476800 : 1864704;
        f.exl3 = true, f.gu_type = f.d_type = kX3;
        l.max_blob = std::max<uint64_t>(l.max_blob, f.bytes);
        l.fmt.push_back(f);
    }
    return l;
}

/// A tensor's entry in the table, and its two scale vectors when it is an EXL3 matrix.
inline std::string entry(const std::string& name, int type, int64_t cols, int64_t rows, uint64_t& at) {
    const auto one = [&](const std::string& n, int t, int64_t c, int64_t r, uint64_t bytes) {
        const std::string text = "\"" + n + "\":{\"type_id\":" + std::to_string(t) + ",\"shape\":[" + std::to_string(c) +
                                 (r > 1 ? "," + std::to_string(r) : "") + "],\"bytes\":" + std::to_string(bytes) + ",\"offset\":" + std::to_string(at) + "},";
        at += bytes;
        return text;
    };
    if (!bk::exl3n::is_type(type)) return one(name, type, cols, rows, matrix_bytes(type, rows, cols));
    const std::string stem = name.substr(0, name.size() - 7);
    std::string text = one(name, type, cols, rows, bk::exl3n::trellis_bytes(type, cols, rows));
    text += one(stem + ".exl3_suh", kTypeF16, cols, 1, (uint64_t) cols * 2);
    return text += one(stem + ".exl3_svh", kTypeF16, rows, 1, (uint64_t) rows * 2);
}

struct Source {
    std::string tensors, draft;
    std::vector<core::Hc8Entry> mixes;
    uint64_t at = 0;

    void tensor(const std::string& name, int type, int64_t cols, int64_t rows = 1) { tensors += entry(name, type, cols, rows, at); }
    void draft_tensor(const std::string& name, const std::string& kind, int type, int64_t cols, int64_t rows = 1) {
        const uint64_t bytes = matrix_bytes(type, rows, cols);
        draft += name + " " + kind + " " + std::to_string(rows) + " " + std::to_string(cols) + " " + std::to_string(at) + " " + std::to_string(bytes) + "\n";
        at += bytes;
    }
    void mix(const std::string& name, int rows, int cols) {
        core::Hc8Entry e{};
        std::snprintf(e.name, sizeof e.name, "%s", name.c_str());
        e.rows = (uint32_t) rows, e.cols = (uint32_t) cols, e.srow = (uint32_t) (cols / 32 + 7) / 8 * 8;
        e.offset = at, e.bytes = (uint64_t) rows * (cols + e.srow * 2);
        at += e.bytes;
        mixes.push_back(e);
    }
};

/// The model's own tensors, the head's `vocab` rows long.
inline Source trunk(const Shape& m = models::qwen4exp::kFlash, const Forms& f = {}, int64_t vocab = 9088) {
    Source s;
    const int64_t E = m.embd, H = kStreams * E, V = m.value(), Q = m.heads * kHeadDim, C = m.conv(), K = kKvHeads * kHeadDim;
    const auto half = [&](const std::string& p) {
        s.tensor(p + "norm.weight", kTypeF16, H);
        s.mix(p + "down.weight", m.lr, (int) H), s.mix(p + "up.weight", (int) H, m.lr);
        if (p.find("output") == std::string::npos) s.mix(p + "inject.weight", kStreams, (int) H);
    };
    s.tensor("token_embd.weight", f.embedding, E, vocab), s.tensor("output.weight", f.head, E, vocab), half("output_hc_");
    for (int l = 0; l < m.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        half(p + "hc_attn_"), half(p + "hc_ffn_");
        s.tensor(p + "hc_attn_inject.weight", f.plain, H, kStreams), s.tensor(p + "hc_ffn_inject.weight", f.plain, H, kStreams);
        s.tensor(p + "ffn_gate_inp.weight", f.plain, E, m.ne), s.tensor(p + "ffn_gate_inp_shexp.weight", f.plain, E);
        s.tensor(p + "ffn_gate_shexp.weight", f.products, E, m.ff), s.tensor(p + "ffn_up_shexp.weight", f.products, E, m.ff);
        s.tensor(p + "ffn_down_shexp.weight", f.down, m.ff, E);
        if (l % 4 == 3) {
            s.tensor(p + "attn_q.weight", f.products, E, 2 * Q), s.tensor(p + "attn_k.weight", f.products, E, K), s.tensor(p + "attn_v.weight", f.products, E, K);
            s.tensor(p + "attn_output.weight", f.products, Q, E);
            s.tensor(p + "indexer.q_proj.weight", f.products, E, kIdxHeads * kIdxDim), s.tensor(p + "indexer.k_proj.weight", f.products, E, kIdxDim);
            for (const char* n : {"attn_q_norm.weight", "attn_k_norm.weight"}) s.tensor(p + n, kTypeBf16, kHeadDim);
            for (const char* n : {"indexer.q_norm.weight", "indexer.k_norm.weight"}) s.tensor(p + n, kTypeBf16, kIdxDim);
        } else {
            s.tensor(p + "attn_qkv.weight", f.products, E, C), s.tensor(p + "attn_gate.weight", f.products, E, V), s.tensor(p + "ssm_out.weight", f.products, V, E);
            s.tensor(p + "ssm_alpha.weight", f.plain, E, m.gdn_v), s.tensor(p + "ssm_beta.weight", f.plain, E, m.gdn_v);
            s.tensor(p + "ssm_conv1d.weight", kTypeBf16, 4, C), s.tensor(p + "ssm_norm.weight", kTypeBf16, kDeltaDim);
            s.tensor(p + "ssm_dt.bias", kTypeBf16, m.gdn_v), s.tensor(p + "ssm_a", kTypeBf16, m.gdn_v);
        }
        if (l != 1) continue;
        for (const char* n : {"ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight"}) s.tensor(p + n, kTypeBf16, H);
        s.tensor(p + "ple_conv1d.weight", kTypeF16, 4, H), s.tensor(p + "ple_key.weight", f.plain, E, H);
        s.tensor(p + "ple_value.weight", f.plain, E, E);
    }
    return s;
}

/// The 2560-wide shape's, with a drafter.
inline Source whole() {
    Source s = trunk();
    const std::string x3 = "exl3_" + std::to_string(kX3);
    const auto x = [&](const std::string& n, int64_t cols, int64_t rows) { s.draft_tensor(n, x3, kX3, cols, rows); };
    x("fc_embedding.weight", 2560, 2560), x("fc_hidden.weight", 2560, 2560);
    s.draft_tensor("pre_fc_norm_embedding.weight", "f32", kTypeF32, 2560), s.draft_tensor("pre_fc_norm_hidden.weight", "f32", kTypeF32, 10240);
    for (const std::string p : {"hyper_connection_mixer.", "attn_hyper_connection.", "mlp_hyper_connection."}) {
        s.draft_tensor(p + "hc_norm.weight", "f32", kTypeF32, 10240);
        s.mix("mtp." + p + "input_mix_weight_down.weight", 320, 10240), s.mix("mtp." + p + "input_mix_weight_up.weight", 10240, 320);
        if (p[0] != 'h') s.mix("mtp." + p + "block_inject_weight.weight", 4, 10240);
    }
    x("self_attn.q_proj.weight", 2560, 12288), x("self_attn.k_proj.weight", 2560, 512), x("self_attn.v_proj.weight", 2560, 512);
    x("self_attn.o_proj.weight", 6144, 2560);
    s.draft_tensor("self_attn.q_norm.weight", "f32", kTypeF32, 256), s.draft_tensor("self_attn.k_norm.weight", "f32", kTypeF32, 256);
    s.draft_tensor("mlp.gate.weight", "f16", kTypeF16, 2560, 512), s.draft_tensor("mlp.shared_expert_gate.weight", "f16", kTypeF16, 2560);
    x("mlp.shared_expert.gate_proj.weight", 2560, 640), x("mlp.shared_expert.up_proj.weight", 2560, 640), x("mlp.shared_expert.down_proj.weight", 640, 2560);
    s.draft += "experts exl3_168 640 2560 0 2476800\n";
    return s;
}

inline Pack read(const std::map<std::string, std::string>& kv, const Source& s, const bk::cpu::ExpertLayout& layout) {
    std::string text = R"({"gguf_kv":{"general.architecture":"qwen4exp")";
    for (const auto& [k, v] : kv) text += ",\"qwen4exp." + k + "\":" + v;
    text += "},\"tensors\":{" + s.tensors;
    if (text.back() == ',') text.pop_back();
    text += "}}";
    core::Json meta;
    std::string err;
    Pack bad;
    if (!core::parse_json(text.data(), text.size(), meta, err)) return bad.error = "json: " + err, bad;
    return read_pack({meta, 4096, layout, s.draft, 1ull << 40, 1ull << 41, 512ull * 2476800, s.mixes, 1ull << 42});
}

}  // namespace basalt::qwen4exp::tiny
