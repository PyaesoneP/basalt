// src/models/qwen4exp/next/calc/ahead.cpp - see ahead.hpp.
#include "models/qwen4exp/next/calc/ahead.hpp"

#include "basalt/core/read_ahead.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/calc/parts.hpp"
#include "next/calc/memory.hpp"

namespace basalt::qwen4exp {

using next::kHere;
using next::On;
using next::Program;
using next::Way;

namespace {

/// The pass under construction: each function appends one part of it to `p`.
struct Ahead : Parts {
    const Scratch& window;
    const AheadScratch& a;

    On here() const { return next::on(p, kAhead); }
    void take(int layer) const;
    void mixer_half(const LayerWeights& w) const;
    void delta_net(const DeltaNetWeights& w, int index) const;
    void attention(const AttentionWeights& w, int index) const;
    void ffn_half(const LayerWeights& w, bool routes) const;
};

void Ahead::take(int layer) const {
    const auto copy = [&](float* to, const float* from, int64_t cols) { here().copy(to, from, (size_t) (rows * cols) * sizeof(float), Way::CardToCard); };
    copy(s.streams, window.streams, c.spec.hyper());
    copy(s.ffn_inject, window.ffn_inject, kStreams);
    copy(s.mixed, window.mixed, c.spec.width);
    shared_expert(here(), c.w.layers[(size_t) layer].ffn);
}

void Ahead::mixer_half(const LayerWeights& w) const {
    bk::HcFusedArgs h = read(w.mixer_read, nullptr);
    h.apply = true, h.bo_prev = s.update, h.inj_prev = s.ffn_inject, h.inject_out = s.mixer_inject;
    h.xq = s.blocks, h.side = true;
    launch(here(), h);
    if (w.layer.mixer == Mixer::DeltaNet) delta_net(w.delta, w.layer.state);
    else attention(w.attn, w.layer.state);
}

/// From the committed state, which a window never writes. The recurrence runs without clusters of blocks: a cluster waits
/// for room the window may never leave it.
void Ahead::delta_net(const DeltaNetWeights& w, int index) const {
    here().launch<&bk::dense_tc_pair>(w.qkv.type, w.qkv.w, a.conv_in, (int) w.qkv.rows, w.z.type, w.z.w, s.z, (int) w.z.rows, s.blocks,
                                      c.spec.width, rows);
    bk::DecRecArgs r = recurrence(w, c.state.delta + index * c.spec.delta_floats());
    r.qkv = a.conv_in, r.h = a.conv_out, r.gate = a.gates, r.beta = a.betas, r.o = a.out;
    r.early_trigger = false;
    here().launch<&bk::dec_gdn_rec_split>(r, rows);
    here().launch<&bk::dec_gdn_rec_norm>(r, rows);
    product(here(), w.out, {s.blocks}, s.update);
}

/// Over the positions the cache holds: the window alone appends its own.
void Ahead::attention(const AttentionWeights& w, int index) const {
    const bk::QsaShapes q = attention_shapes(c.spec);
    const KvCache& k = c.state.kv[(size_t) index];
    product(here(), w.q, {s.blocks, s.mixed}, s.q_gate);
    product(here(), w.idx_q, {s.blocks, s.mixed}, s.idx_q);
    here().launch<&bk::qsa_dec_q_post>(queries(w, k, window), rows, q, c.rope);
    here().launch<&bk::qsa_block_scores>(k.pooled, k.dead, s.idx_q, window.step, rows, s.idx_blocks, q, s.scores, kHere, -1, true);
    here().launch<&bk::qsa_block_topk_ref>(s.scores, window.step, rows, s.idx_blocks, s.chosen_cells, q, s.chosen);
    attend(here(), here(), k, s.chosen, window.step, nullptr);
    here().launch<&bk::native_quantize_q8_1>(s.gated, s.blocks, (int) c.spec.q_cols(), rows);
    product(here(), w.out, {s.blocks, s.gated}, s.update);
}

void Ahead::ffn_half(const LayerWeights& w, bool routes) const {
    bk::HcFusedArgs h = ffn_read(w.ffn_read, w.ffn, nullptr);
    if (!routes) h.w_router = nullptr, h.logits = h.weights = nullptr, h.ids = nullptr;
    h.xq = s.blocks, h.side = true;
    launch(here(), h);
}

}  // namespace

std::string ahead_refusal(const Spec& s, const Weights& w) {
    for (const LayerWeights& l : w.layers)
        if (l.layer.mixer == Mixer::DeltaNet && !bk::dense_tc_pair_supported(l.delta.qkv.type, l.delta.z.type, s.width))
            return "--read-ahead gpu does not take the format of this pack's DeltaNet projections";
    return {};
}

AheadScratch lay_ahead(const Spec& s, const Settings& set, next::Cursor& c) {
    const int64_t R = set.rows;
    AheadScratch a;
    a.s = lay_scratch(s, set, c);
    a.s.shared = a.s.update;   // the whole feed-forward half
    a.conv_in = next::take<float>(c, R * s.conv_cols()), a.conv_out = next::take<float>(c, R * s.conv_cols());
    a.gates = next::take<float>(c, R * s.delta_heads), a.betas = next::take<float>(c, R * s.delta_heads);
    a.out = next::take<float>(c, R * s.value_cols());
    return a;
}

Program ahead_program(const Card& c, const Scratch& window, const AheadScratch& a, int layer, int rows, float* scores) {
    Program p;
    const Ahead all{{c, a.s, p, rows}, window, a};
    const int to = layer + core::kReadAheadLead;
    all.take(layer);
    for (int l = layer + 1; l <= to; ++l) {
        const LayerWeights& w = c.w.layers[(size_t) l];
        all.mixer_half(w);
        all.ffn_half(w, l == to);
        if (l < to) all.shared_expert(all.here(), w.ffn);
    }
    all.here().copy(scores, a.s.route, (size_t) rows * (size_t) c.spec.experts * sizeof(float), Way::CardToHost);
    return p;
}

}  // namespace basalt::qwen4exp
