// tests/models/qwen4exp/next/tiny.hpp - a pack's metadata, tensor table and drafter index in the family's 2560-wide shape, for
// the tests of the pure code. No tensor has bytes.
#pragma once

#include "basalt/kernels/exl3_native.hpp"
#include "models/qwen4exp/next/calc/spec.hpp"
#include "models/qwen4exp/next/calc/weights.hpp"

#include <map>
#include <string>

namespace basalt::qwen4exp::tiny {

constexpr int kX3 = 172;   ///< an EXL3 type for its products

inline std::map<std::string, std::string> keys() {
    return {{"block_count", "48"}, {"embedding_length", "2560"}, {"attention.head_count", "24"}, {"ssm.time_step_rank", "48"},
            {"expert_feed_forward_length", "640"}, {"hyper_connection.low_rank", "320"}, {"expert_used_count", "10"},
            {"expert_count", "512"}, {"context_length", "262144"}};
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

inline Source whole() {
    Source s;
    const auto half = [&](const std::string& p) {
        s.tensor(p + "norm.weight", kTypeF16, 10240);
        s.mix(p + "down.weight", 320, 10240), s.mix(p + "up.weight", 10240, 320);
        if (p.find("output") == std::string::npos) s.mix(p + "inject.weight", 4, 10240);
    };
    s.tensor("token_embd.weight", kTypeBf16, 2560, 9088), s.tensor("output.weight", kX3, 2560, 9088), half("output_hc_");
    for (int l = 0; l < 48; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        half(p + "hc_attn_"), half(p + "hc_ffn_");
        s.tensor(p + "hc_attn_inject.weight", kTypeF16, 10240, 4), s.tensor(p + "hc_ffn_inject.weight", kTypeF16, 10240, 4);
        s.tensor(p + "ffn_gate_inp.weight", kTypeF16, 2560, 512), s.tensor(p + "ffn_gate_inp_shexp.weight", kTypeF16, 2560);
        s.tensor(p + "ffn_gate_shexp.weight", kX3, 2560, 640), s.tensor(p + "ffn_up_shexp.weight", kX3, 2560, 640);
        s.tensor(p + "ffn_down_shexp.weight", kX3, 640, 2560);
        if (l % 4 == 3) {
            s.tensor(p + "attn_q.weight", kX3, 2560, 12288), s.tensor(p + "attn_k.weight", kX3, 2560, 512), s.tensor(p + "attn_v.weight", kX3, 2560, 512);
            s.tensor(p + "attn_output.weight", kX3, 6144, 2560);
            s.tensor(p + "indexer.q_proj.weight", kX3, 2560, 512), s.tensor(p + "indexer.k_proj.weight", kX3, 2560, 128);
            for (const char* n : {"attn_q_norm.weight", "attn_k_norm.weight"}) s.tensor(p + n, kTypeBf16, 256);
            for (const char* n : {"indexer.q_norm.weight", "indexer.k_norm.weight"}) s.tensor(p + n, kTypeBf16, 128);
        } else {
            s.tensor(p + "attn_qkv.weight", kX3, 2560, 10240), s.tensor(p + "attn_gate.weight", kX3, 2560, 6144), s.tensor(p + "ssm_out.weight", kX3, 6144, 2560);
            s.tensor(p + "ssm_alpha.weight", kTypeF16, 2560, 48), s.tensor(p + "ssm_beta.weight", kTypeF16, 2560, 48);
            s.tensor(p + "ssm_conv1d.weight", kTypeBf16, 4, 10240), s.tensor(p + "ssm_norm.weight", kTypeBf16, 128);
            s.tensor(p + "ssm_dt.bias", kTypeBf16, 48), s.tensor(p + "ssm_a", kTypeBf16, 48);
        }
        if (l != 1) continue;
        for (const char* n : {"ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight"}) s.tensor(p + n, kTypeBf16, 10240);
        s.tensor(p + "ple_conv1d.weight", kTypeF16, 4, 10240), s.tensor(p + "ple_key.weight", kTypeF16, 2560, 10240);
        s.tensor(p + "ple_value.weight", kTypeF16, 2560, 2560);
    }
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
