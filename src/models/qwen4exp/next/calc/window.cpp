// src/models/qwen4exp/next/calc/window.cpp - see window.hpp.
#include "models/qwen4exp/next/calc/window.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_native.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

using next::kHere;
using next::On;
using next::on;
using next::Program;
using next::Start;

namespace {

constexpr int kCommitBlocks = 32, kStageBlocks = 8;

bk::W16 plain_format(const Matrix& m) { return m.type == kTypeF16 ? bk::W16::F16 : bk::W16::Bf16; }

/// The DeltaNet layers whose commit runs beside the next window: all but the first.
bool commits_late(const Layer& l) { return l.mixer == Mixer::DeltaNet && l.state > 0; }

/// The commits of `n` DeltaNet layers from the one of index `first`.
bk::GdnCommitLayers commits(const Card& c, int first, int n) {
    const Spec& s = c.spec;
    const Records& r = c.records;
    const int64_t conv = r.rows * s.conv_cols(), heads = (int64_t) r.rows * s.delta_heads;
    bk::GdnCommitLayers a;
    a.state = c.state.delta + first * s.delta_floats();
    a.h = r.conv_out + first * conv, a.qkv = r.conv_in + first * conv;
    a.gate = r.gates + first * heads, a.beta = r.betas + first * heads;
    a.state_stride = (size_t) s.delta_floats(), a.h_stride = (size_t) conv, a.gb_stride = (size_t) heads;
    a.C = (int) s.conv_cols(), a.h_k = kDeltaKeys, a.h_v = s.delta_heads, a.n_layers = n;
    a.n_keep = r.commit;
    return a;
}

bk::NativeExpertLayout expert_layout(const bk::cpu::NativeFmt& f) {
    bk::NativeExpertLayout l = bk::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
    for (int i = 0; i < 3; ++i) l.x3_suh[i] = f.x3_suh[i], l.x3_svh[i] = f.x3_svh[i], l.x3_tr[i] = f.x3_tr[i];
    return l;
}

/// The window under construction: each function appends one part of it to `p`.
struct Window {
    const Card& c;
    const Scratch& s;
    Program& p;
    int rows;

    On main() const { return on(p, kMain); }
    On overlapping() const { return main().starting(Start::Overlap); }
    const LayerWeights& layer(int l) const { return c.w.layers[(size_t) l]; }
    int layers() const { return (int) c.w.layers.size(); }
    /// Whether the last commit's remaining layers go on beside layer `l`'s experts: when the layer after it is one of
    /// them, or has no state they change.
    bool commits_beside(int l) const { return l + 1 < layers() && (commits_late(layer(l + 1).layer) || layer(l + 1).layer.mixer == Mixer::Attention); }

    void product(On to, const Matrix& m, const void* x, float* y) const {
        to.launch<&bk::native_mmvq>(m.type, m.w, x, y, (int) m.cols, (int) m.rows, rows);
    }
    void plain_product(On to, const Matrix& m, const float* x, float* y) const {
        to.launch<&bk::bf16_gemv_fp32_mmvf_multi>(x, m.cols, m.w16(), plain_format(m), y, m.rows, m.cols, m.rows, rows);
    }

    void inputs() const;
    void ngram_rows() const;
    void ngram_join(const NgramWeights& w) const;
    bk::HcFusedArgs read(const Read& r, const float* next_norm) const;
    void mixer(int l) const;
    void delta_net(const DeltaNetWeights& w, int index) const;
    void keys(const AttentionWeights& w, int index) const;
    void attention(const AttentionWeights& w, int index) const;
    void route(int l) const;
    bk::DmRouteArgs tiers(int l) const;
    void shared_expert(const FfnWeights& w) const;
    bk::GdnLazyPf warmed(int l) const;
    void experts(int l) const;
    void head() const;
};

void Window::inputs() const {
    const EmbeddingWeights& e = c.w.embedding;
    main().launch<&bk::gdn_commit_finish>(commits(c, 0, 1), c.records.claims, kHere, c.blocks);
    main().launch<&bk::copy_i32x3_from_mapped>(s.tokens, c.io.tokens, rows, s.step, c.io.step, rows * bk::kStepCount, s.pos, c.io.pos,
                                               s.rows * (c.spec.heads + kKvHeads + kIdxHeads));
    main().launch<&bk::iq_embed_rows>(e.type, e.rows, e.row_bytes, s.tokens, rows, c.spec.width, s.embedded, kHere, e.first, e.n_first);
    main().launch<&bk::broadcast_streams>(s.embedded, s.streams, c.spec.width, kStreams, rows);
}

/// The n-gram rows' products beside the first layer: the CPU is still reading the rows when the window starts.
void Window::ngram_rows() const {
    const On side = on(p, kNgram);
    main().signal(kNgramFork);
    side.wait(kNgramFork);
    side.launch<&bk::wait_flag_ge>(c.io.ngram_in, 1u);
    side.launch<&bk::copy_from_mapped>(s.ngram, c.io.ngram, (int64_t) rows * c.spec.width);
    plain_product(side, c.w.ngram.key, s.ngram, s.ngram_key);
    plain_product(side, c.w.ngram.value, s.ngram, s.ngram_value);
    side.signal(kNgramJoin);
}

/// The layer before's update and the n-gram rows into the streams.
void Window::ngram_join(const NgramWeights& w) const {
    main().wait(kNgramJoin);
    bk::PleWindowArgs a;
    a.R = s.streams, a.block_out = s.update, a.inject = s.ffn_inject;
    a.key = s.ngram_key, a.value = s.ngram_value;
    a.history = c.state.ngram, a.hist_snap = c.records.ngram;
    a.scratch = s.ngram_work, a.T = rows;
    bk::PleWeights by;
    by.norm_key = w.norm_key, by.norm_query = w.norm_query, by.norm_conv = w.norm_conv;
    if (w.conv_f16) by.conv1d_f16 = static_cast<const uint16_t*>(w.conv);
    else by.conv1d_f32 = static_cast<const float*>(w.conv);
    main().launch<&bk::native_ple_window>(a, by);
}

/// The streams' read by `r`: the 8-bit copies of its matrices are all there is of them.
bk::HcFusedArgs Window::read(const Read& r, const float* next_norm) const {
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

void Window::mixer(int l) const {
    const LayerWeights& w = layer(l);
    if (w.layer.ngram) ngram_join(c.w.ngram);
    bk::HcFusedArgs h = read(w.mixer_read, w.ffn_read.norm);
    h.apply = l > 0 && !w.layer.ngram;
    h.bo_prev = s.update, h.inj_prev = s.ffn_inject, h.inject_out = s.mixer_inject;
    h.xq = s.blocks, h.next_early = true;
    main().starting(h.apply ? Start::Overlap : Start::OverlapInner).launch<&bk::hc_fused_read>(h);
    if (commits_late(w.layer)) main().wait(kLazyJoin);   // its commit may still be on its way
    if (w.layer.mixer == Mixer::DeltaNet) delta_net(w.delta, w.layer.state);
    else attention(w.attn, w.layer.state);
}

void Window::delta_net(const DeltaNetWeights& w, int index) const {
    const Spec& sp = c.spec;
    const bk::GdnCommitLayers at = commits(c, index, 1);
    float* const conv_in = const_cast<float*>(at.qkv);
    overlapping().launch<&bk::dense_tc_pair>(w.qkv.type, w.qkv.w, conv_in, (int) w.qkv.rows, w.z.type, w.z.w, s.z, (int) w.z.rows,
                                             s.blocks, sp.width, rows);
    bk::DecRecArgs a;
    a.state = at.state, a.qkv = conv_in, a.conv_w = w.conv, a.x = s.mixed;
    a.w_alpha = w.alpha.w16(), a.w_beta = w.beta.w16(), a.ab_f16 = w.alpha.type == kTypeF16;
    a.dt = w.dt, a.ssm_a = w.a, a.z = s.z, a.gamma = w.norm;
    a.h = const_cast<float*>(at.h), a.gate = const_cast<float*>(at.gate), a.beta = const_cast<float*>(at.beta), a.yq = s.blocks;
    a.C = at.C, a.n_embd = sp.width, a.h_k = at.h_k, a.h_v = at.h_v, a.eps = kEps;
    overlapping().launch<&bk::dec_gdn_rec>(a, rows);
    product(overlapping(), w.out, s.blocks, s.update);
}

bk::QsaDecKvPost appended(const Card& c, const Scratch& s, const AttentionWeights& w, int index) {
    const KvCache& k = c.state.kv[(size_t) index];
    bk::QsaDecKvPost a;
    a.kcur = s.k, a.vcur = s.v, a.pos_k = s.pos_k, a.k_norm = w.k_norm, a.steps = s.step;
    a.k_q = k.k_codes, a.v_q = k.v_codes, a.k_scale = k.k_scales, a.v_scale = k.v_scales, a.k_pool = k.k, a.v_pool = k.v;
    a.page_table = c.state.pages;
    a.idx_raw = c.records.idx_keys + (int64_t) index * c.records.rows * kIdxDim, a.idx_k_norm = w.idx_k_norm;
    a.tail = k.tail, a.dead = k.dead, a.pooled = k.pooled, a.block_pos = k.block_pos;
    a.tail_snap = c.records.idx_tails + index * (attention_shapes(c.spec).idx_block - 1) * kIdxDim;
    a.max_cells = (int) c.state.cells, a.eps = kEps;
    return a;
}

/// An attention's keys and values into its cache and its indexer's keys and queries, on streams beside its queries: the
/// block scores wait for the indexer's keys, the attention for the cache.
void Window::keys(const AttentionWeights& w, int index) const {
    const bk::QsaShapes a = attention_shapes(c.spec);
    const On keys = on(p, kKeys), values = on(p, kValues), indexer = on(p, kIndex);
    const auto first = [](On o) { return o.starting(Start::OverlapInner); };
    bk::QsaDecKvPost rows_in = appended(c, s, w, index), index_in = rows_in;
    rows_in.part = 1, index_in.part = 2;
    main().signal(kMixerRead);
    for (const On& o : {keys, values, indexer}) o.wait(kMixerRead);
    product(first(values), w.v, s.blocks, s.v);
    values.signal(kValuesOut);
    product(first(indexer), w.idx_k, s.blocks, const_cast<float*>(index_in.idx_raw));
    indexer.launch<&bk::qsa_dec_kv_post>(index_in, rows, a, c.rope);
    indexer.signal(kIndexed);
    product(first(values), w.idx_q, s.blocks, s.idx_q);
    product(first(keys), w.k, s.blocks, s.k);
    keys.wait(kValuesOut);
    keys.launch<&bk::qsa_dec_kv_post>(rows_in, rows, a, c.rope);
    keys.signal(kKeysIn);
    values.signal(kIndexQueriesOut);
}

void Window::attention(const AttentionWeights& w, int index) const {
    const bk::QsaShapes a = attention_shapes(c.spec);
    const KvCache& k = c.state.kv[(size_t) index];
    keys(w, index);
    product(overlapping(), w.q, s.blocks, s.q_gate);
    main().wait(kIndexQueriesOut);
    bk::QsaDecQPost q;
    q.q_full = s.q_gate, q.qcur = s.q, q.pos_q = s.pos, q.q_norm = w.q_norm;
    q.q_idx = s.idx_q, q.pos_i = s.pos_i, q.idx_q_norm = w.idx_q_norm, q.eps = kEps;
    main().launch<&bk::qsa_dec_q_post>(q, rows, a, c.rope);
    main().wait(kKeysIn);
    main().wait(kIndexed);
    overlapping().launch<&bk::qsa_block_scores>(k.pooled, k.dead, s.idx_q, s.step, rows, s.idx_blocks, a, s.scores, kHere, -1, true);
    overlapping().launch<&bk::qsa_block_topk>(s.scores, s.step, rows, s.idx_blocks, s.chosen_cells, a, s.chosen, kHere, -1);
    bk::QsaAttnPools pools;
    pools.k_pool = k.k, pools.v_pool = k.v, pools.k_q = k.k_codes, pools.v_q = k.v_codes;
    pools.k_scale = k.k_scales, pools.v_scale = k.v_scales, pools.page_table = c.state.pages;
    overlapping().launch<&bk::qsa_dec_attn>(s.q, pools, s.chosen, s.step, s.chosen_cells, a, s.attn_work, s.attended, rows, kHere,
                                            s.q_gate, s.gated, s.blocks, nullptr);
    product(overlapping(), w.out, s.blocks, s.update);
}

/// The feed-forward half's read and its router, then each side's part of the experts: the card's plan here, the ring for
/// the CPU, the staged copies and the shared expert on streams of their own.
void Window::route(int l) const {
    const LayerWeights& w = layer(l);
    bk::HcFusedArgs h = read(w.ffn_read, l + 1 < layers() ? layer(l + 1).mixer_read.norm : c.w.head_read.norm);
    h.apply = true, h.bo_prev = s.update, h.inj_prev = s.mixer_inject, h.inject_out = s.ffn_inject;
    h.w_router = w.ffn.router.w16(), h.router_f16 = w.ffn.router.type == kTypeF16;
    h.logits = s.route, h.ids = s.ids, h.weights = s.share;
    overlapping().launch<&bk::hc_fused_read>(h);

    bk::DmRouteArgs plan = tiers(l), ring = plan;
    plan.mode = 1, ring.mode = 2;
    const On bell = on(p, kRing), stage = on(p, kStage);
    main().signal(kSharedFork);
    on(p, kShared).wait(kSharedFork);
    main().signal(kRingFork);
    bell.wait(kRingFork);
    bell.launch<&bk::dec_moe_route>(ring);
    bell.signal(kRingJoin);
    main().launch<&bk::dec_moe_route>(plan);
    if (c.experts.ram != nullptr) {
        main().signal(kStageFork);
        stage.wait(kStageFork);
        stage.launch<&bk::dec_moe_stage>(plan, c.experts.staging, c.experts.stride, (int64_t) c.spec.blob_bytes(l), kStageBlocks);
        stage.signal(kStageJoin);
    }
    shared_expert(w.ffn);
}

/// Where layer `l`'s experts are and where their inputs go.
bk::DmRouteArgs Window::tiers(int l) const {
    const Spec& sp = c.spec;
    const ExpertTables& t = c.experts;
    const int64_t at = (int64_t) l * sp.experts, held = (int64_t) l * s.rows;
    bk::DmRouteArgs a;
    a.ids = s.ids, a.w = s.share, a.x = s.mixed;
    a.n_tok = rows, a.k = sp.used, a.n_embd = sp.width, a.n_expert = sp.experts, a.layer = l;
    a.res0 = t.slot + at, a.cache_base = t.slots, a.slot_off = t.slot_at, a.blob = (long long) sp.max_blob;
    a.plan = t.plan, a.xq = s.expert_blocks, a.xq_pub = t.ring_blocks;
    a.ring_m = c.io.rings + l, a.x_m = c.io.inputs + held * sp.width;
    a.xq_m = c.io.input_blocks + held * (int64_t) bk::native_q8_1_bytes(sp.width), a.rows = true;
    a.host_seq_m = c.io.rung, a.ring = (uint32_t) l + 1, a.ctr = t.arrivals;
    if (t.ram != nullptr) a.stage_src = t.ram + at, a.stage_k = t.share + (int64_t) l * (bk::kDmCap + 1);
    return a;
}

void Window::shared_expert(const FfnWeights& w) const {
    bk::NativeSharedWeights by;
    by.gate_type = w.gate.type, by.gate_data = w.gate.w, by.up_type = w.up.type, by.up_data = w.up.w;
    by.down_type = w.down.type, by.down_data = w.down.w, by.q8_1 = s.shared_blocks;
    const On side = on(p, kShared);
    side.launch<&bk::shared_expert_multi>(rows, s.mixed, by, w.shared_gate.w16(), plain_format(w.shared_gate), s.shared_hidden, s.shared_up,
                                          s.shared_gate, s.shared, c.spec.width, c.spec.ff);
    side.signal(kSharedJoin);
}

/// What the late commits also bring into the card's L2 while layer `l` waits for the CPU: the next layer's weights in the
/// order they are read.
bk::GdnLazyPf Window::warmed(int l) const {
    const LayerWeights& w = layer(l + 1);
    bk::GdnLazyPf a;
    int n = 0;
    const auto add = [&](const void* at, uint64_t bytes) {
        if (bytes / 16 > 0) a.p[n] = at, a.n[n++] = bytes / 16 * 16;
    };
    const auto matrix = [&](const Matrix& m) { add(m.w, (uint64_t) bk::iq_row_bytes(m.type, m.cols) * (uint64_t) m.rows); };
    if (w.layer.mixer == Mixer::DeltaNet) for (const Matrix* m : {&w.delta.qkv, &w.delta.z, &w.delta.out}) matrix(*m);
    else for (const Matrix* m : {&w.attn.q, &w.attn.k, &w.attn.v, &w.attn.idx_q, &w.attn.idx_k, &w.attn.out}) matrix(*m);
    for (const Mix* m : {&w.ffn_read.down, &w.ffn_read.inject, &w.ffn_read.up}) add(m->codes, m->bytes);
    for (const Matrix* m : {&w.ffn.router, &w.ffn.shared_gate}) add(m->w, m->bytes);
    a.ids = s.ids, a.n_ids = rows * c.spec.used, a.n_expert = c.spec.experts;
    a.ptab = c.experts.card + (int64_t) l * c.spec.experts;
    return a;
}

/// The card's own experts, the staged ones once they are there, and the layer's update from them and the CPU's.
void Window::experts(int l) const {
    const ExpertTables& t = c.experts;
    const auto ring = (uint32_t) l + 1;
    if (commits_beside(l)) {
        const On late = on(p, kLazy);
        main().signal(kLazyFork);
        late.wait(kLazyFork);
        const Layer& after = layer(l + 1).layer;
        late.launch<&bk::gdn_commit_beside>(commits(c, 1, c.spec.delta_layers - 1), c.records.claims, commits_late(after) ? after.state : 0,
                                            t.cpu_seen, ring, c.blocks, warmed(l));
        late.signal(kLazyJoin);
    }
    const bk::NativeExpertLayout form = expert_layout(c.spec.expert_fmt[(size_t) l]);
    const auto run = [&](const bk::DmTailLists& lists) {
        main().launch<&bk::dec_moe_exl3_tail>(lists, form, s.expert_blocks, s.expert_work, s.pairs, t.tail_sync);
    };
    bk::DmPlan* const m = t.plan;
    run({m->ptr, m->start, m->counts, m->dst, m->tok});
    if (t.ram != nullptr) {
        main().wait(kStageJoin);
        run({m->sptr, m->sstart, m->scounts, m->sdst, m->stok});
    }
    main().wait(kSharedJoin);
    main().wait(kRingJoin);
    main().launch<&bk::dec_moe_combine>(s.pairs, c.io.results, m, s.share, s.shared, s.update, c.spec.width, c.spec.used, rows, ring,
                                        kHere, c.io.done, t.cpu_seen, nullptr, c.looks_ahead);
}

void Window::head() const {
    if (commits_beside(layers() - 2) && !commits_late(layer(layers() - 1).layer)) main().wait(kLazyJoin);
    bk::HcFusedArgs h = read(c.w.head_read, nullptr);
    h.apply = true, h.bo_prev = s.update, h.inj_prev = s.ffn_inject, h.mixed = s.final, h.xq = s.blocks;
    main().launch<&bk::hc_fused_read>(h);
    product(main(), c.w.head.m, s.blocks, s.logits);
}

}  // namespace

std::string window_refusal(const Spec& s, const Weights& w) {
    const auto exl3 = [](const Matrix& m) { return bk::exl3n::is_type(m.type); };
    for (size_t l = 0; l < s.expert_fmt.size(); ++l) {
        const bk::cpu::NativeFmt& f = s.expert_fmt[l];
        const LayerWeights& at = w.layers[l];
        const bool mixer = at.layer.mixer == Mixer::DeltaNet
            ? exl3(at.delta.qkv) && exl3(at.delta.z) && exl3(at.delta.out)
            : exl3(at.attn.q) && exl3(at.attn.k) && exl3(at.attn.v) && exl3(at.attn.out) && exl3(at.attn.idx_q) && exl3(at.attn.idx_k);
        if (!f.exl3 || !bk::dec_moe_tail_formats_ok(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type) || !mixer || !exl3(at.ffn.gate))
            return "layer " + std::to_string(l) + " is not of EXL3 matrices, the only ones this engine's windows run";
    }
    if (!exl3(w.head.m)) return "the output head is no EXL3 matrix, the only one this engine's windows run";
    if (!w.ngram.key.plain()) return "the n-gram key matrix is not of 16-bit values, the only ones this engine's windows run";
    return {};
}

Program window_program(const Card& c, const Scratch& s, int rows) {
    Program p;
    const Window w{c, s, p, rows};
    w.inputs();
    for (int l = 0; l < w.layers(); ++l) {
        w.mixer(l);
        if (l == 0) w.ngram_rows();
        w.route(l);
        w.experts(l);
    }
    w.head();
    return p;
}

Program commit_program(const Card& c) {
    Program p;
    const On to = on(p, kCommit);
    const Records& r = c.records;
    const bk::QsaShapes a = attention_shapes(c.spec);
    to.launch<&bk::copy_i32_from_mapped>(r.commit, c.io.commit, 2 + r.rows);
    to.launch<&bk::gdn_commit_begin>(r.claims, c.io.commit + 2 + r.rows, c.io.begun);
    bk::QsaCommitLayers k;
    k.pos = r.commit + 2, k.epsilon = kEps, k.n_layers = c.spec.attn_layers, k.n_tok = r.rows;
    for (const LayerWeights& w : c.w.layers) {
        if (w.layer.mixer != Mixer::Attention) continue;
        const int i = w.layer.state;
        const KvCache& kv = c.state.kv[(size_t) i];
        k.layer[i] = {r.idx_keys + (int64_t) i * r.rows * kIdxDim, r.idx_tails + i * (a.idx_block - 1) * kIdxDim, w.attn.idx_k_norm,
                      kv.tail, kv.dead, kv.pooled, kv.block_pos, (int) c.state.cells};
    }
    to.launch<&bk::native_qsa_indexer_commit_layers>(k, a, c.rope);
    const int64_t past = c.spec.hyper() * kNgramPast;
    to.launch<&bk::copy_indexed>(c.state.ngram, r.ngram, past, r.commit + 1, past);
    to.launch<&bk::gdn_commit_layers_dyn>(commits(c, 0, 1), r.claims, kHere, kCommitBlocks);
    return p;
}

Program late_commit_program(const Card& c) {
    Program p;
    const int n = c.spec.delta_layers - 1;
    on(p, kCommit).launch<&bk::gdn_commit_lazy>(commits(c, 1, n), c.records.claims, n, nullptr, 0u, kHere, c.blocks, nullptr);
    return p;
}

Program reset_program(const Card& c) {
    Program p;
    const State& s = c.state;
    on(p).fill(s.delta, 0, (size_t) (c.spec.delta_layers * c.spec.delta_floats()) * 4);
    on(p).fill(s.ngram, 0, (size_t) (c.spec.hyper() * kNgramPast) * 4);
    for (const KvCache& k : s.kv) {
        on(p).fill(k.tail, 0, (size_t) ((attention_shapes(c.spec).idx_block - 1) * kIdxDim) * 4);
        on(p).fill(k.dead, 0, (size_t) kIdxDim * 4);
        on(p).fill(k.block_pos, 0, 4);
    }
    return p;
}

WindowInputs window_inputs(const Spec& s, int most_rows, const std::vector<int32_t>& tokens, int64_t pos, const std::vector<int32_t>& rotary) {
    const bk::QsaShapes a = attention_shapes(s);
    const int heads[] = {s.heads, kKvHeads, kIdxHeads};
    WindowInputs in;
    in.tokens = tokens;
    in.step.resize(tokens.size() * bk::kStepCount);
    in.pos.resize((size_t) most_rows * (size_t) (heads[0] + heads[1] + heads[2]));
    for (size_t r = 0; r < tokens.size(); ++r) {
        bk::qsa_step_fill(in.step.data() + r * bk::kStepCount, pos + (int64_t) r, a);
        size_t part = 0;
        for (const int n : heads) {
            std::fill_n(in.pos.begin() + (std::ptrdiff_t) (part + r * (size_t) n), n, rotary[r]);
            part += (size_t) most_rows * (size_t) n;
        }
    }
    return in;
}

std::vector<int32_t> commit_words(int kept, int64_t pos, int most_rows, int32_t number) {
    std::vector<int32_t> w{kept, kept - 1};
    for (int r = 0; r < most_rows; ++r) w.push_back(r < kept ? (int32_t) (pos + r) : -1);
    w.push_back(number);
    return w;
}

}  // namespace basalt::qwen4exp
