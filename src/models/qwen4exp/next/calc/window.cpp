// src/models/qwen4exp/next/calc/window.cpp - see window.hpp.
#include "models/qwen4exp/next/calc/window.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/calc/parts.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

using next::kHere;
using next::On;
using next::on;
using next::Program;
using next::Start;

namespace {

constexpr int kCommitBlocks = 32, kStageBlocks = 8;
constexpr int kStagedGroups = 4;   // a layer rarely has more staged experts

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
struct Window : Parts {
    const LayerWeights& layer(int l) const { return c.w.layers[(size_t) l]; }
    int layers() const { return (int) c.w.layers.size(); }
    /// Whether the last commit's remaining layers go on beside layer `l`'s experts: when the layer after it is one of
    /// them, or has no state they change.
    bool commits_beside(int l) const { return l + 1 < layers() && (commits_late(layer(l + 1).layer) || layer(l + 1).layer.mixer == Mixer::Attention); }

    void inputs() const;
    void ngram_rows() const;
    void ngram_join(const NgramWeights& w) const;
    void mixer(int l) const;
    void delta_net(const DeltaNetWeights& w, int index) const;
    void plain_delta_net(const DeltaNetWeights& w, const bk::GdnCommitLayers& at) const;
    void keys(const AttentionWeights& w, int index) const;
    void attention(const AttentionWeights& w, int index) const;
    void route(int l) const;
    bk::DmRouteArgs tiers(int l) const;
    bk::GdnLazyPf warmed(int l) const;
    void grouped(int l, const bk::DmTailLists& list, int side_by_side) const;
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
    const Rows in{s.ngram_blocks, s.ngram};
    if (!c.w.ngram.key.plain()) side.launch<&bk::native_quantize_q8_1>(s.ngram, s.ngram_blocks, c.spec.width, rows);
    product(side, c.w.ngram.key, in, s.ngram_key);
    product(side, c.w.ngram.value, in, s.ngram_value);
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
    main().launch<&bk::native_ple_window>(a, ngram_weights(w));
}

void Window::mixer(int l) const {
    const LayerWeights& w = layer(l);
    if (w.layer.ngram) ngram_join(c.w.ngram);
    bk::HcFusedArgs h = read(w.mixer_read, w.ffn_read.norm);
    h.apply = l > 0 && !w.layer.ngram && !layer(l - 1).steered;
    h.bo_prev = s.update, h.inj_prev = s.ffn_inject, h.inject_out = s.mixer_inject;
    h.xq = s.blocks, h.next_early = true;
    launch(main().starting(h.apply ? Start::Overlap : Start::OverlapInner), h);
    if (commits_late(w.layer)) main().wait(kLazyJoin);   // its commit may still be on its way
    if (w.layer.mixer == Mixer::DeltaNet) delta_net(w.delta, w.layer.state);
    else attention(w.attn, w.layer.state);
}

void Window::delta_net(const DeltaNetWeights& w, int index) const {
    const Spec& sp = c.spec;
    const bk::GdnCommitLayers at = commits(c, index, 1);
    if (w.qkv.plain()) return plain_delta_net(w, at);
    const Rows in{s.blocks, s.mixed};
    float* const conv_in = const_cast<float*>(at.qkv);
    if (bk::dense_tc_pair_supported(w.qkv.type, w.z.type, sp.width)) {
        overlapping().launch<&bk::dense_tc_pair>(w.qkv.type, w.qkv.w, conv_in, (int) w.qkv.rows, w.z.type, w.z.w, s.z, (int) w.z.rows,
                                                 s.blocks, sp.width, rows);
    } else {
        product(overlapping(), w.qkv, in, conv_in);
        product(overlapping(), w.z, in, s.z);
    }
    bk::DecRecArgs a = recurrence(w, at.state);
    a.qkv = conv_in, a.h = const_cast<float*>(at.h), a.gate = const_cast<float*>(at.gate), a.beta = const_cast<float*>(at.beta);
    overlapping().launch<&bk::dec_gdn_rec>(a, rows);
    product(overlapping(), w.out, {s.blocks}, s.update);
}

/// One of 16-bit matrices, whose products take their rows as they are.
void Window::plain_delta_net(const DeltaNetWeights& w, const bk::GdnCommitLayers& at) const {
    const Spec& sp = c.spec;
    const Rows in{nullptr, s.mixed};
    float *const conv_in = const_cast<float*>(at.qkv), *const conv = const_cast<float*>(at.h);
    float *const gate = const_cast<float*>(at.gate), *const beta = const_cast<float*>(at.beta);
    product(main(), w.qkv, in, conv_in);
    main().launch<&bk::gdn_conv_l2_multi>(at.state + sp.delta_state(), conv_in, w.conv, conv, at.C, 2 * kDeltaKeys, kEps, rows, kHere, 0);
    main().launch<&bk::gdn_ab_multi>(s.mixed, w.alpha.w16(), w.beta.w16(), plain_format(w.alpha), w.dt, w.a, gate, beta, sp.width,
                                     sp.delta_heads, rows);
    product(main(), w.z, in, s.z);
    main().launch<&bk::gdn_step_norm_multi>(at.state, conv, at.C, gate, beta, s.z, w.norm, kEps, s.value, kDeltaKeys, sp.delta_heads, rows,
                                            nullptr, kHere, 0);
    product(main(), w.out, {nullptr, s.value}, s.update);
}

bk::QsaDecKvPost appended(const Card& c, const Scratch& s, const AttentionWeights& w, int index) {
    const KvCache& k = c.state.kv[(size_t) index];
    bk::QsaDecKvPost a;
    a.kcur = s.k, a.vcur = s.v, a.pos_k = s.pos_k, a.k_norm = w.k_norm, a.steps = s.step;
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
    const On keys = on(p, kKeys), values = on(p, kValues), indexer = on(p, kIndex);
    const auto first = [](On o) { return o.starting(Start::OverlapInner); };
    const Rows in{s.blocks, s.mixed};
    bk::QsaDecKvPost rows_in = appended(c, s, w, index), index_in = rows_in;
    rows_in.part = 1, index_in.part = 2;
    main().signal(kMixerRead);
    for (const On& o : {keys, values, indexer}) o.wait(kMixerRead);
    product(first(values), w.v, in, s.v);
    values.signal(kValuesOut);
    product(first(indexer), w.idx_k, in, const_cast<float*>(index_in.idx_raw));
    indexer.launch<&bk::qsa_dec_kv_post>(index_in, rows, attention_shapes(c.spec), c.rope);
    indexer.signal(kIndexed);
    product(first(values), w.idx_q, in, s.idx_q);
    product(first(keys), w.k, in, s.k);
    keys.wait(kValuesOut);
    append(keys, rows_in, c.state.kv[(size_t) index]);
    keys.signal(kKeysIn);
    values.signal(kIndexQueriesOut);
}

void Window::attention(const AttentionWeights& w, int index) const {
    const bk::QsaShapes a = attention_shapes(c.spec);
    const KvCache& k = c.state.kv[(size_t) index];
    keys(w, index);
    product(overlapping(), w.q, {s.blocks, s.mixed}, s.q_gate);
    main().wait(kIndexQueriesOut);
    main().launch<&bk::qsa_dec_q_post>(queries(w, k, s), rows, a, c.rope);
    main().wait(kKeysIn);
    main().wait(kIndexed);
    overlapping().launch<&bk::qsa_block_scores>(k.pooled, k.dead, s.idx_q, s.step, rows, s.idx_blocks, a, s.scores, kHere, -1, true);
    overlapping().launch<&bk::qsa_block_topk>(s.scores, s.step, rows, s.idx_blocks, s.chosen_cells, a, s.chosen, kHere, -1);
    attend(overlapping(), overlapping(), k, s.chosen, s.step, s.blocks);
    product(overlapping(), w.out, {s.blocks, s.gated}, s.update);
}

/// The feed-forward half's read and its router, then each side's part of the experts: the card's plan here, the ring for
/// the CPU, the staged copies and the shared expert on streams of their own.
void Window::route(int l) const {
    const LayerWeights& w = layer(l);
    const float* const after = l + 1 < layers() ? layer(l + 1).mixer_read.norm : c.w.head_read.norm;
    launch(overlapping(), ffn_read(w.ffn_read, w.ffn, after));
    bk::ResidentTabs held;
    held.add(c.experts.slot + (int64_t) l * c.spec.experts);
    if (c.routes.prior > 0) main().launch<&bk::route_prior_top10>(s.route, held, c.routes.prior, s.ids, s.share, rows, nullptr);
    if (c.routes.kept > 0)
        main().launch<&bk::route_tail_skip>(s.ids, s.share, held, rows * c.spec.used, c.spec.used, c.routes.kept, c.spec.experts, nullptr);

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
    shared_expert(on(p, kShared), w.ffn);
    on(p, kShared).signal(kSharedJoin);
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
    a.xq_m = blocks_of_inputs(sp, c.io, s.rows, l), a.rows = true;
    a.host_seq_m = c.io.rung, a.ring = (uint32_t) l + 1, a.ctr = t.arrivals;
    if (t.ram != nullptr) a.stage_src = t.ram + at, a.stage_k = t.share + (int64_t) l * (bk::kDmCap + 1);
    return a;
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
    const auto matrix = [&](const Matrix& m) { add(m.w, m.plain() ? m.bytes : (uint64_t) bk::iq_row_bytes(m.type, m.cols) * (uint64_t) m.rows); };
    if (w.layer.mixer == Mixer::DeltaNet) for (const Matrix* m : {&w.delta.qkv, &w.delta.z, &w.delta.out}) matrix(*m);
    else for (const Matrix* m : {&w.attn.q, &w.attn.k, &w.attn.v, &w.attn.idx_q, &w.attn.idx_k, &w.attn.out}) matrix(*m);
    for (const Mix* m : {&w.ffn_read.down, &w.ffn_read.inject, &w.ffn_read.up}) add(m->codes, m->bytes);
    for (const Matrix* m : {&w.ffn.router, &w.ffn.shared_gate}) add(m->w, m->bytes);
    a.ids = s.ids, a.n_ids = rows * c.spec.used, a.n_expert = c.spec.experts;
    a.ptab = c.experts.card + (int64_t) l * c.spec.experts;
    return a;
}

/// The pairs of one list of the card's plan. Up to `side_by_side` experts have blocks of their own; the results do not depend on it.
void Window::grouped(int l, const bk::DmTailLists& list, int side_by_side) const {
    const bk::cpu::NativeFmt& f = c.spec.expert_fmt[(size_t) l];
    const int pairs = rows * c.spec.used;
    if (f.fp8) return main().launch<&bk::dec_moe_fp8_tail>(list, s.mixed, s.expert_work, s.pairs, c.spec.width, c.spec.ff, pairs);
    if (f.exl3) return main().launch<&bk::dec_moe_exl3_tail>(list, expert_layout(f), s.expert_blocks, s.expert_work, s.pairs, c.experts.tail_sync);
    main().launch<&bk::native_expert_grouped>(expert_layout(f), list.ptr, list.start, list.n_groups, list.dst, list.tok, pairs, pairs,
                                              s.expert_blocks, s.expert_work, s.pairs, kHere, side_by_side);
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
    bk::DmPlan* const m = t.plan;
    grouped(l, {m->ptr, m->start, m->counts, m->dst, m->tok}, rows * c.spec.used);
    if (t.ram != nullptr) {
        main().wait(kStageJoin);
        grouped(l, {m->sptr, m->sstart, m->scounts, m->sdst, m->stok}, kStagedGroups);
    }
    main().wait(kSharedJoin);
    main().wait(kRingJoin);
    main().launch<&bk::dec_moe_combine>(s.pairs, c.io.results, m, s.share, s.shared, s.update, c.spec.width, c.spec.used, rows, ring,
                                        kHere, c.io.done, t.cpu_seen, nullptr, c.looks_ahead);
    // (the first layer has no direction: the n-gram rows join its update)
    if (layer(l).steered)
        main().launch<&bk::cvec_apply>(s.streams, (int64_t) l, rows, c.spec.hyper(), s.update, c.spec.width, s.ffn_inject, kStreams, true);
}

void Window::head() const {
    if (commits_beside(layers() - 2) && !commits_late(layer(layers() - 1).layer)) main().wait(kLazyJoin);
    bk::HcFusedArgs h = head_read(c.w.head_read);
    h.apply = !layer(layers() - 1).steered;
    launch(main(), h);
    head_product(main(), {s.blocks, s.final}, s.logits);
}

}  // namespace

std::string window_refusal(const Spec& s) {
    for (size_t l = 0; l < s.expert_fmt.size(); ++l) {
        const bk::cpu::NativeFmt& f = s.expert_fmt[l];
        const bool taken = f.exl3 || f.fp8 ? bk::dec_moe_tail_formats_ok(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type)
                                           : bk::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type);
        if (!taken) return "layer " + std::to_string(l) + ": no kernel takes its experts' format";
    }
    return {};
}

Program window_program(const Card& c, const Scratch& s, int rows) {
    Program p;
    const Window w{{c, s, p, rows}};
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
