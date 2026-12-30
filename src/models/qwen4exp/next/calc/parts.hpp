// src/models/qwen4exp/next/calc/parts.hpp - the steps windows and the drafter share.
#pragma once

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "models/qwen4exp/next/data/card.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/calc/program.hpp"

namespace basalt::qwen4exp {

inline bk::W16 plain_format(const Matrix& m) { return m.type == kTypeF16 ? bk::W16::F16 : bk::W16::Bf16; }

/// The n-gram rows' join as its kernels take it, its projections apart.
inline bk::PleWeights ngram_weights(const NgramWeights& w) {
    bk::PleWeights by;
    by.norm_key = w.norm_key, by.norm_query = w.norm_query, by.norm_conv = w.norm_conv;
    if (w.conv_f16) by.conv1d_f16 = static_cast<const uint16_t*>(w.conv);
    else by.conv1d_f32 = static_cast<const float*>(w.conv);
    return by;
}

/// A cache as the attention kernels take it.
inline bk::QsaAttnPools pools(const State& st, const KvCache& k) {
    bk::QsaAttnPools a;
    a.k_pool = k.k, a.v_pool = k.v, a.k_q = k.k_codes, a.v_q = k.v_codes;
    a.k_scale = k.k_scales, a.v_scale = k.v_scales, a.page_table = st.pages;
    return a;
}

/// A program under construction over `rows` rows of the scratch: each function appends one part of it to `p`.
struct Parts {
    const Card& c;
    const Scratch& s;
    next::Program& p;
    int rows;

    next::On main() const { return next::on(p, kMain); }
    next::On overlapping() const { return main().starting(next::Start::Overlap); }

    void product(next::On to, const Matrix& m, const void* x, float* y) const {
        to.launch<&bk::native_mmvq>(m.type, m.w, x, y, (int) m.cols, (int) m.rows, rows);
    }
    void plain_product(next::On to, const Matrix& m, const float* x, float* y) const {
        to.launch<&bk::bf16_gemv_fp32_mmvf_multi>(x, m.cols, m.w16(), plain_format(m), y, m.rows, m.cols, m.rows, rows);
    }

    /// The streams' read by `r`: the 8-bit copies of its matrices are all there is of them. `next_norm`: the next read's.
    bk::HcFusedArgs read(const Read& r, const float* next_norm) const {
        const auto matrix = [](const Mix& m) { return reinterpret_cast<const uint16_t*>(m.codes); };
        bk::HcFusedArgs h;
        h.T = rows, h.R = h.R_out = s.streams;
        h.w_norm = r.norm, h.w_down = matrix(r.down), h.w_up = matrix(r.up), h.w_inject = matrix(r.inject);
        h.q_down = r.down.codes, h.s_down = r.down.scales, h.q_up = r.up.codes, h.s_up = r.up.scales;
        h.q_inject = r.inject.codes, h.s_inject = r.inject.scales;
        h.eps = kEps, h.lo = s.low, h.rs = s.rms, h.xn = s.normed, h.mixed = s.mixed;
        h.pf[0] = next_norm, h.pf_bytes[0] = next_norm == nullptr ? 0 : (size_t) c.spec.hyper() * sizeof(float);
        return h;
    }
    /// The feed-forward half's: the mixer's update goes in first, and the router runs behind it.
    bk::HcFusedArgs ffn_read(const Read& r, const FfnWeights& w, const float* next_norm) const {
        bk::HcFusedArgs h = read(r, next_norm);
        h.apply = true, h.bo_prev = s.update, h.inj_prev = s.mixer_inject, h.inject_out = s.ffn_inject;
        h.w_router = w.router.w16(), h.router_f16 = w.router.type == kTypeF16;
        h.logits = s.route, h.ids = s.ids, h.weights = s.share;
        return h;
    }
    /// The head's: the last layer's update goes in first.
    bk::HcFusedArgs head_read(const Read& r) const {
        bk::HcFusedArgs h = read(r, nullptr);
        h.apply = true, h.bo_prev = s.update, h.inj_prev = s.ffn_inject, h.mixed = s.final, h.xq = s.blocks;
        return h;
    }
    /// A DeltaNet's recurrence from `state`; where its rows' records go is the caller's to say.
    bk::DecRecArgs recurrence(const DeltaNetWeights& w, const float* state) const {
        bk::DecRecArgs a;
        a.state = state, a.conv_w = w.conv, a.x = s.mixed;
        a.w_alpha = w.alpha.w16(), a.w_beta = w.beta.w16(), a.ab_f16 = w.alpha.type == kTypeF16;
        a.dt = w.dt, a.ssm_a = w.a, a.z = s.z, a.gamma = w.norm, a.yq = s.blocks;
        a.C = (int) c.spec.conv_cols(), a.n_embd = c.spec.width, a.h_k = kDeltaKeys, a.h_v = c.spec.delta_heads, a.eps = kEps;
        return a;
    }
    /// An attention's queries and its indexer's, turned to the positions of `at`'s rows.
    bk::QsaDecQPost queries(const AttentionWeights& w, const Scratch& at) const {
        bk::QsaDecQPost q;
        q.q_full = s.q_gate, q.qcur = s.q, q.pos_q = at.pos, q.q_norm = w.q_norm;
        q.q_idx = s.idx_q, q.pos_i = at.pos_i, q.idx_q_norm = w.idx_q_norm, q.eps = kEps;
        return q;
    }
    void shared_expert(next::On to, const FfnWeights& w) const {
        bk::NativeSharedWeights by;
        by.gate_type = w.gate.type, by.gate_data = w.gate.w, by.up_type = w.up.type, by.up_data = w.up.w;
        by.down_type = w.down.type, by.down_data = w.down.w, by.q8_1 = s.shared_blocks;
        to.launch<&bk::shared_expert_multi>(rows, s.mixed, by, w.shared_gate.w16(), plain_format(w.shared_gate), s.shared_hidden, s.shared_up,
                                            s.shared_gate, s.shared, c.spec.width, c.spec.ff);
    }
};

}  // namespace basalt::qwen4exp
