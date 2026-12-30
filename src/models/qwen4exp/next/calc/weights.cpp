// src/models/qwen4exp/next/calc/weights.cpp - see weights.hpp.
#include "models/qwen4exp/next/calc/weights.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "models/qwen4exp/next/calc/spec.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace basalt::qwen4exp {
namespace {

/// Lays one tensor after another from `at`, named under a prefix, and lists them. The first that does not fit its reader
/// ends in the plan's error.
struct Placer {
    const Pack& pack;
    WeightPlan& plan;
    next::Cursor& at;
    std::string under;

    void fail(const std::string& why) const {
        if (plan.error.empty()) plan.error = why;
    }
    const Tensor* find(const std::string& name, int64_t rows, int64_t cols) const {
        const auto it = pack.tensors.find(under + name);
        if (it == pack.tensors.end()) return fail(under + name + " is missing"), nullptr;
        if (it->second.rows * it->second.cols != rows * cols || (rows > 1 && it->second.rows != rows))
            return fail(under + name + " is [" + std::to_string(it->second.rows) + "][" + std::to_string(it->second.cols) + "], not [" +
                        std::to_string(rows) + "][" + std::to_string(cols) + "]"), nullptr;
        return &it->second;
    }
    uint8_t* put(const std::string& name, uint64_t bytes, Widen widen) const {
        auto* const to = next::take<uint8_t>(at, (int64_t) bytes);
        plan.tensors.push_back({under + name, bytes, widen, to});
        return to;
    }
    /// A product's matrix; `plain`: its reader takes 16-bit values only.
    Matrix matrix(const std::string& name, int64_t rows, int64_t cols, bool plain = false) const {
        const Tensor* const t = find(name, rows, cols);
        if (t == nullptr) return {};
        const uint64_t bytes = t->type == kTypeF32 || (plain && !is_plain16(t->type)) ? 0 : matrix_bytes(t->type, rows, cols);
        if (bytes == 0) return fail(under + name + " is of type " + std::to_string(t->type) + ", which its product does not take"), Matrix{};
        if (is_plain16(t->type) && t->type != pack.spec.plain) return fail(under + name + " is not of the 16-bit format of the pack's other matrices"), Matrix{};
        return {put(name, bytes, Widen::None), t->type, rows, cols, bytes};
    }
    /// A vector its reader takes as F32.
    const float* f32(const std::string& name, int64_t n, Widen widen = Widen::Same) const {
        const Tensor* const t = find(name, 1, n);
        if (t == nullptr) return nullptr;
        if (t->type != kTypeF32 && !is_plain16(t->type)) return fail(under + name + " is no vector of plain values"), nullptr;
        return (const float*) put(name, (uint64_t) n * 4, t->type == kTypeF32 ? Widen::None : widen);   // F32 values are final
    }
    Mix mix(const std::string& name, int64_t rows, int64_t cols) const {
        const auto it = pack.mixes.find(under + name);
        if (it == pack.mixes.end() || it->second.rows != rows || it->second.cols != cols)
            return fail("the pack has no 8-bit copy of " + under + name), Mix{};
        const uint8_t* const to = put(name, it->second.bytes, Widen::None);
        plan.tensors.back().mix = true;
        return {(const int8_t*) to, (const uint16_t*) (to + rows * cols), it->second.bytes};
    }
};

Read read(const Placer& p, const Spec& s, const std::string& norm, const std::string& down, const std::string& up, const std::string& inject) {
    Read r;
    r.norm = p.f32(norm, s.hyper(), Widen::OnePlus);
    r.down = p.mix(down, s.rank, s.hyper()), r.up = p.mix(up, s.hyper(), s.rank);
    if (!inject.empty()) r.inject = p.mix(inject, kStreams, s.hyper());
    return r;
}
Read read(const Placer& p, const Spec& s, const std::string& half, bool writes) {
    Read r = read(p, s, half + "norm.weight", half + "down.weight", half + "up.weight", writes ? half + "inject.weight" : "");
    if (writes) r.inject_whole = p.matrix(half + "inject.weight", kStreams, s.hyper(), true);
    return r;
}

DeltaNetWeights delta_net(const Placer& p, const Spec& s) {
    DeltaNetWeights d;
    d.qkv = p.matrix("attn_qkv.weight", s.conv_cols(), s.width), d.z = p.matrix("attn_gate.weight", s.value_cols(), s.width);
    d.out = p.matrix("ssm_out.weight", s.width, s.value_cols());
    d.alpha = p.matrix("ssm_alpha.weight", s.delta_heads, s.width, true), d.beta = p.matrix("ssm_beta.weight", s.delta_heads, s.width, true);
    d.conv = p.f32("ssm_conv1d.weight", s.conv_cols() * kDeltaConv), d.norm = p.f32("ssm_norm.weight", kDeltaDim);
    d.dt = p.f32("ssm_dt.bias", s.delta_heads), d.a = p.f32("ssm_a", s.delta_heads, Widen::NegExp);
    return d;
}

AttentionWeights attention(const Placer& p, const Spec& s) {
    AttentionWeights a;
    a.q = p.matrix("attn_q.weight", 2 * s.q_cols(), s.width), a.out = p.matrix("attn_output.weight", s.width, s.q_cols());
    a.k = p.matrix("attn_k.weight", s.kv_cols(), s.width), a.v = p.matrix("attn_v.weight", s.kv_cols(), s.width);
    a.idx_q = p.matrix("indexer.q_proj.weight", kIdxHeads * kIdxDim, s.width), a.idx_k = p.matrix("indexer.k_proj.weight", kIdxDim, s.width);
    a.q_norm = p.f32("attn_q_norm.weight", kHeadDim, Widen::OnePlus), a.k_norm = p.f32("attn_k_norm.weight", kHeadDim, Widen::OnePlus);
    a.idx_q_norm = p.f32("indexer.q_norm.weight", kIdxDim, Widen::OnePlus), a.idx_k_norm = p.f32("indexer.k_norm.weight", kIdxDim, Widen::OnePlus);
    if (a.q.plain() != a.k.plain() || a.q.plain() != a.v.plain() || a.q.plain() != a.out.plain() || a.idx_q.plain() != a.idx_k.plain() ||
        (a.q.plain() && !a.idx_q.plain()))
        p.fail(p.under + "attn_*: quantized and plain projections in one layer");
    return a;
}

FfnWeights ffn(const Placer& p, const Spec& s) {
    FfnWeights f;
    f.router = p.matrix("ffn_gate_inp.weight", s.experts, s.width, true), f.shared_gate = p.matrix("ffn_gate_inp_shexp.weight", 1, s.width, true);
    f.gate = p.matrix("ffn_gate_shexp.weight", s.ff, s.width), f.up = p.matrix("ffn_up_shexp.weight", s.ff, s.width);
    f.down = p.matrix("ffn_down_shexp.weight", s.width, s.ff);
    if (f.gate.plain() != f.up.plain() || f.gate.plain() != f.down.plain()) p.fail(p.under + "ffn_*_shexp: quantized and plain projections in one expert");
    return f;
}

NgramWeights ngram(const Placer& p, const Spec& s) {
    NgramWeights n;
    n.key = p.matrix("ple_key.weight", s.hyper(), s.width), n.value = p.matrix("ple_value.weight", s.width, s.width, true);
    n.norm_key = p.f32("ple_norm_key.weight", s.hyper(), Widen::OnePlus);
    n.norm_query = p.f32("ple_norm_query.weight", s.hyper(), Widen::OnePlus);
    n.norm_conv = p.f32("ple_norm_conv.weight", s.hyper(), Widen::OnePlus);
    const auto conv = p.pack.tensors.find(p.under + "ple_conv1d.weight");
    n.conv_f16 = conv != p.pack.tensors.end() && conv->second.type == kTypeF16;
    if (!n.conv_f16) n.conv = p.f32("ple_conv1d.weight", s.hyper() * 4);
    else if (p.find("ple_conv1d.weight", s.hyper(), 4) != nullptr) n.conv = p.put("ple_conv1d.weight", (uint64_t) s.hyper() * 8, Widen::None);
    return n;
}

DraftWeights drafter(const Placer& p, const Spec& s) {
    DraftWeights d;
    d.from_embedding = p.matrix("fc_embedding.weight", s.width, s.width), d.from_streams = p.matrix("fc_hidden.weight", s.width, s.width);
    d.embedding_norm = p.f32("pre_fc_norm_embedding.weight", s.width), d.streams_norm = p.f32("pre_fc_norm_hidden.weight", s.hyper());
    const auto half = [&](const std::string& name, bool writes) {
        return read(p, s, name + "hc_norm.weight", name + "input_mix_weight_down.weight", name + "input_mix_weight_up.weight",
                    writes ? name + "block_inject_weight.weight" : "");
    };
    d.head_read = half("hyper_connection_mixer.", false);
    d.layer.layer = {Mixer::Attention, 0, false};
    d.layer.mixer_read = half("attn_hyper_connection.", true), d.layer.ffn_read = half("mlp_hyper_connection.", true);
    AttentionWeights& a = d.layer.attn;
    a.q = p.matrix("self_attn.q_proj.weight", 2 * s.q_cols(), s.width), a.out = p.matrix("self_attn.o_proj.weight", s.width, s.q_cols());
    a.k = p.matrix("self_attn.k_proj.weight", s.kv_cols(), s.width), a.v = p.matrix("self_attn.v_proj.weight", s.kv_cols(), s.width);
    a.q_norm = p.f32("self_attn.q_norm.weight", kHeadDim), a.k_norm = p.f32("self_attn.k_norm.weight", kHeadDim);
    FfnWeights& f = d.layer.ffn;
    f.router = p.matrix("mlp.gate.weight", s.draft_experts, s.width, true), f.shared_gate = p.matrix("mlp.shared_expert_gate.weight", 1, s.width, true);
    f.gate = p.matrix("mlp.shared_expert.gate_proj.weight", s.ff, s.width), f.up = p.matrix("mlp.shared_expert.up_proj.weight", s.ff, s.width);
    f.down = p.matrix("mlp.shared_expert.down_proj.weight", s.width, s.ff);
    d.experts = next::take<uint8_t>(p.at, (int64_t) ((uint64_t) s.draft_experts * s.draft_blob));
    return d;
}

EmbeddingWeights embedding(const Placer& p, const Spec& s, next::Cursor& ram) {
    EmbeddingWeights e;
    const Tensor* const t = p.find("token_embd.weight", s.vocab, s.width);
    if (t == nullptr) return e;
    if (!bk::embed_type_supported(t->type)) return p.fail("token_embd.weight is of a type the card does not unpack"), e;
    e.type = t->type, e.row_bytes = bk::iq_row_bytes(t->type, s.width), e.n_first = std::min<int64_t>(kFirstRows, s.vocab);
    const Placer in_ram{p.pack, p.plan, ram, p.under};
    e.rows = in_ram.put("token_embd.weight", (uint64_t) s.vocab * e.row_bytes, Widen::None);
    p.plan.tensors.back().in_ram = true;
    e.first = p.put("token_embd.weight", (uint64_t) e.n_first * e.row_bytes, Widen::None);
    return e;
}

}  // namespace

WeightPlan place_weights(const Pack& pack, bool drafts, next::Cursor& card, next::Cursor& ram) {
    const Spec& s = pack.spec;
    WeightPlan plan;
    Weights& w = plan.at;
    const Placer top{pack, plan, card, ""};
    w.embedding = embedding(top, s, ram);
    for (const Layer& layer : s.layers) {
        const Placer p{pack, plan, card, "blk." + std::to_string(w.layers.size()) + "."};
        LayerWeights& l = w.layers.emplace_back();
        l.layer = layer;
        if (layer.ngram) w.ngram = ngram(p, s);
        l.mixer_read = read(p, s, "hc_attn_", true);
        if (layer.mixer == Mixer::DeltaNet) l.delta = delta_net(p, s);
        else l.attn = attention(p, s);
        l.ffn_read = read(p, s, "hc_ffn_", true);
        l.ffn = ffn(p, s);
    }
    w.head_read = read(top, s, "output_hc_", false);
    w.head.m = top.matrix("output.weight", s.vocab, s.width);
    w.head.planes = w.head.m.type == 8 && bk::q80p_supported(s.width, 1);
    if (w.head.m.type == 14 && bk::q6k_vhead_supported(s.width, s.vocab, 1))
        w.head.screen = next::take<uint8_t>(card, (int64_t) bk::q6k_vproxy_bytes(s.vocab));
    if (drafts) w.draft = drafter({pack, plan, card, "mtp."}, s);
    return plan;
}

WidenPlan plan_widening(const Pack& pack, const std::vector<Placed>& tensors) {
    WidenPlan w;
    for (const Placed& t : tensors) {
        if (t.widen == Widen::None) continue;
        const auto n = (int64_t) (t.bytes / 4);
        w.vectors.push_back({&t, pack.tensors.at(t.name).type, n, w.in_bytes, w.out_bytes});
        w.in_bytes += next::round_up((uint64_t) n * 2, 64), w.out_bytes += next::round_up((uint64_t) n * 4, 64);
    }
    return w;
}

void widen(Widen how, int type, const uint16_t* in, int64_t n, float* out) {
    for (int64_t i = 0; i < n; ++i) {
        const float w = type == kTypeF16 ? bk::f32_from_f16(in[i]) : std::bit_cast<float>((uint32_t) in[i] << 16);
        out[i] = how == Widen::OnePlus ? 1.0f + w : how == Widen::NegExp ? (float) -std::exp((double) w) : w;
    }
}

core::LoadPlan weight_reads(const Pack& pack, const WeightPlan& plan, const WidenPlan& widened, uint8_t* values, int fd, int card) {
    core::LoadPlan reads;
    const int file = reads.file_fd(fd);
    const auto add = [&](uint64_t offset, uint64_t bytes, uint8_t* to, bool in_ram, uint64_t count) {
        core::LoadItem item;
        item.file = file, item.off = offset, item.bytes = bytes, item.device = card, item.count = count;
        if (in_ram) item.host = to;
        else item.dev = to;
        reads.add(item);
    };
    for (const Placed& t : plan.tensors) {
        if (t.widen != Widen::None) continue;
        if (t.mix) {
            const MixEntry& m = pack.mixes.at(t.name);
            add(m.offset, m.bytes, t.to, false, m.bytes);
            continue;
        }
        for (const Piece& from : pack.tensors.at(t.name).pieces) {
            const uint64_t bytes = std::min(from.bytes, t.bytes);   // (fewer: the embedding's first rows)
            add(from.offset, bytes, t.to + from.to, t.in_ram, bytes);
        }
    }
    for (const Widened& v : widened.vectors)
        add(pack.tensors.at(v.tensor->name).pieces[0].offset, (uint64_t) v.n * 2, values + v.in, true, 0);
    if (plan.at.draft.experts != nullptr) {
        const uint64_t bytes = (uint64_t) pack.spec.draft_experts * pack.spec.draft_blob;
        add(pack.draft_experts_at, bytes, const_cast<uint8_t*>(plan.at.draft.experts), false, bytes);
    }
    return reads;
}

}  // namespace basalt::qwen4exp
