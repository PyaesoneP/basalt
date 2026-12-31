// src/models/qwen4exp/next/calc/parts.hpp - the steps windows and the drafter share.
#pragma once

#include "basalt/kernels/exl3_native.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "models/qwen4exp/next/calc/kv_rows.hpp"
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
    name_rows(a, k.k, k.v), a.page_table = st.pages;
    return a;
}

/// The rows a product reads: a quantized matrix takes them in 8-bit blocks, one of 16-bit values as they are.
struct Rows {
    void* blocks = nullptr;
    const float* values = nullptr;
};

/// Whether one kernel does a read with all that comes with it.
inline bool reads_fused(const Spec& s) { return bk::hc_fused_covers(s.width, s.rank, s.experts, s.used); }

/// Whether the tensor cores' kernel for the GGUF formats takes the matrix (EXL3 has kernels of its own).
inline bool on_tensor_cores(const Matrix& m) {
    return !bk::exl3n::is_type(m.type) && bk::dense_tc_type_on(m.type) && bk::dense_tc_supported(m.type, (int) m.cols, (int) m.rows, m.w);
}

/// A program under construction over `rows` rows of the scratch: each function appends one part of it to `p`.
struct Parts {
    const Card& c;
    const Scratch& s;
    next::Program& p;
    int rows;

    next::On main() const { return next::on(p, kMain); }
    next::On overlapping() const { return main().starting(next::Start::Overlap); }

    void product(next::On to, const Matrix& m, const Rows& x, float* y) const {
        if (m.plain()) to.launch<&bk::bf16_gemv_fp32_mmvf_multi>(x.values, m.cols, m.w16(), plain_format(m), y, m.rows, m.cols, m.rows, rows);
        else if (on_tensor_cores(m)) to.launch<&bk::dense_tc>(m.type, m.w, x.blocks, y, (int) m.cols, (int) m.rows, rows);
        else to.launch<&bk::native_mmvq>(m.type, m.w, x.blocks, y, (int) m.cols, (int) m.rows, rows);
    }
    /// The output head's: its rows are read once for the window, and its values are the format's own kernel's.
    void head_product(next::On to, const Rows& x, float* logits) const {
        const Matrix& m = c.w.head.m;
        if (m.plain() || !on_tensor_cores(m)) return product(to, m, x, logits);
        to.launch<&bk::native_mmvq>(m.type, m.w, x.blocks, logits, (int) m.cols, (int) m.rows, rows);
    }

    /// The streams' read by `r`: the 8-bit copies of its matrices are all there is of them. `next_norm`: the next read's.
    bk::HcFusedArgs read(const Read& r, const float* next_norm) const {
        const auto matrix = [](const Mix& m) { return reinterpret_cast<const uint16_t*>(m.codes); };
        bk::HcFusedArgs h;
        h.n_embd = c.spec.width, h.T = rows, h.R = h.R_out = s.streams;
        h.w_norm = r.norm, h.w_down = matrix(r.down), h.w_up = matrix(r.up), h.w_inject = matrix(r.inject);
        h.q_down = r.down.codes, h.s_down = r.down.scales, h.q_up = r.up.codes, h.s_up = r.up.scales;
        h.q_inject = r.inject.codes, h.s_inject = r.inject.scales;
        h.eps = kEps, h.lo = s.low, h.rs = s.rms, h.xn = s.normed, h.mixed = s.mixed;
        h.pf[0] = next_norm, h.pf_bytes[0] = next_norm == nullptr ? 0 : (size_t) c.spec.hyper() * sizeof(float);
        return h;
    }
    /// A read, its router and the 8-bit blocks of its row.
    void launch(next::On to, const bk::HcFusedArgs& h) const {
        const int E = c.spec.width, N = c.spec.experts;
        if (reads_fused(c.spec)) return to.launch<&bk::hc_fused_read>(h);
        to.launch<&bk::hc8_read>(h, E, kStreams, c.spec.rank);
        if (h.w_router != nullptr) {
            to.launch<&bk::bf16_gemv_fp32_mmvf_multi>(h.mixed, E, h.w_router, h.router_f16 ? bk::W16::F16 : bk::W16::Bf16, h.logits, N, E, N, h.T);
            to.launch<&bk::router_top10>(h.logits, h.T, N, c.spec.used, h.ids, h.weights);
        }
        if (h.xq != nullptr) to.launch<&bk::native_quantize_q8_1>(h.mixed, h.xq, E, h.T);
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
    /// The rows' keys and values into `k`; `a` says all but where.
    void append(next::On to, bk::QsaDecKvPost a, const KvCache& k) const {
        const bk::QsaShapes q = attention_shapes(c.spec);
        name_rows(a, k.k, k.v);
        if (k.k.fmt == k.v.fmt) return to.launch<&bk::qsa_dec_kv_post>(a, rows, q, c.rope);
        // 8-bit keys and 4-bit values: a step's kernel takes both of one format, so each is both of its own
        const int64_t heads = (int64_t) rows * kKvHeads, row = c.spec.kv_cols();
        to.launch<&bk::native_qsa_rms_norm_weighted>(a.kcur, a.k_norm, a.kcur, kHeadDim, (int) heads, a.eps);
        to.launch<&bk::native_rope_apply>(a.kcur, a.kcur, (int) heads, kHeadDim, (int) q.n_rot, c.rope, a.pos_k);
        to.launch<&bk::fwht256_cuda>(s.v, s.v, heads);
        for (int r = 0; r < rows; ++r) {
            const int32_t* const step = a.steps + r * bk::kStepCount;
            to.launch<&bk::kv_append_q8_step>(a.k_q, a.k_q, a.k_scale, a.k_scale, a.page_table, step, s.k + r * row, s.k + r * row, q, next::kHere, nullptr);
            to.launch<&bk::kv_append_q4_step>(a.v_q4, a.v_q4, a.page_table, step, s.v + r * row, s.v + r * row, q, next::kHere, nullptr, a.kv_fp4);
        }
    }
    /// The rows' queries over the `chosen` cells of `k`, gated, and in 8-bit blocks into `blocks` unless that is null: the
    /// first launch starts as `first` says, the blocks' as `last` does.
    void attend(next::On first, next::On last, const KvCache& k, const int32_t* chosen, const int32_t* step, void* blocks) const {
        const bk::QsaShapes a = attention_shapes(c.spec);
        const bk::QsaAttnPools from = pools(c.state, k);
        const int cells = s.chosen_cells;
        if (!rotated(k.v.fmt))
            return first.launch<&bk::qsa_dec_attn>(s.q, from, chosen, step, cells, a, s.attn_work, s.attended, rows, next::kHere, s.q_gate, s.gated, blocks, nullptr);
        if (k.k.fmt == k.v.fmt)
            first.launch<&bk::qsa_dec_attn>(s.q, from, chosen, step, cells, a, s.attn_work, s.attended, rows, next::kHere, nullptr, nullptr, nullptr, nullptr);
        else first.launch<&bk::qsa_decode_attn_batch>(s.q, from, chosen, step, cells, a, s.attn_work, s.attended, rows);
        const next::On after = first.starting(next::Start::After);
        const int heads = rows * c.spec.heads;
        after.launch<&bk::fwht256_cuda>(s.attended, s.attended, heads);
        after.launch<&bk::native_qsa_gate_apply>(s.attended, s.q_gate, s.gated, heads, kHeadDim);
        if (blocks != nullptr) last.launch<&bk::native_quantize_q8_1>(s.gated, blocks, (int) c.spec.q_cols(), rows);
    }
    /// An attention's queries of `k` and its indexer's, turned to the positions of `at`'s rows.
    bk::QsaDecQPost queries(const AttentionWeights& w, const KvCache& k, const Scratch& at) const {
        bk::QsaDecQPost q;
        q.q_full = s.q_gate, q.qcur = s.q, q.pos_q = at.pos, q.q_norm = w.q_norm;
        q.q_idx = s.idx_q, q.pos_i = at.pos_i, q.idx_q_norm = w.idx_q_norm, q.eps = kEps;
        q.rot = rotated(k.k.fmt);
        return q;
    }
    void shared_expert(next::On to, const FfnWeights& w) const {
        if (w.gate.plain()) return plain_shared_expert(to, w);
        bk::NativeSharedWeights by;
        by.gate_type = w.gate.type, by.gate_data = w.gate.w, by.up_type = w.up.type, by.up_data = w.up.w;
        by.down_type = w.down.type, by.down_data = w.down.w, by.q8_1 = s.shared_blocks;
        to.launch<&bk::shared_expert_multi>(rows, s.mixed, by, w.shared_gate.w16(), plain_format(w.shared_gate), s.shared_hidden, s.shared_up,
                                            s.shared_gate, s.shared, c.spec.width, c.spec.ff);
    }
    void plain_shared_expert(next::On to, const FfnWeights& w) const {
        const Rows in{nullptr, s.mixed};
        product(to, w.gate, in, s.shared_hidden);
        product(to, w.up, in, s.shared_up);
        to.launch<&bk::shared_swiglu_f32>(s.shared_hidden, s.shared_up, s.shared_hidden, (int64_t) rows * c.spec.ff);
        product(to, w.down, {nullptr, s.shared_hidden}, s.shared);
        product(to, w.shared_gate, in, s.shared_gate);
        to.launch<&bk::shared_sigmoid_rows_f32>(s.shared, s.shared_gate, rows, c.spec.width);
    }
};

}  // namespace basalt::qwen4exp
