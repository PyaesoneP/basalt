// src/models/qwen4exp/next/calc/draft.cpp - see draft.hpp.
#include "models/qwen4exp/next/calc/draft.hpp"

#include "basalt/kernels/exl3_native.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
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

/// The drafter's expert blobs: the gate's matrix, the up's and the down's, one after another.
bk::NativeExpertLayout expert_form(const Spec& s) {
    const int type = s.draft_expert_type;
    const bk::exl3n::BlobLayout in = bk::exl3n::blob_layout(type, s.width, s.ff), out = bk::exl3n::blob_layout(type, s.ff, s.width);
    bk::NativeExpertLayout l = bk::native_expert_layout(type, type, s.width, s.ff);
    for (int i = 0; i < 3; ++i) {
        const bk::exl3n::BlobLayout& m = i < 2 ? in : out;
        l.x3_tr[i] = i * in.bytes, l.x3_suh[i] = i * in.bytes + m.suh, l.x3_svh[i] = i * in.bytes + m.svh;
    }
    return l;
}

/// Each function appends one part of a step to `p`. A chained step's kernels start while the one before them still runs.
struct Draft : Parts {
    const DraftScratch& d;
    int first;       ///< its row in the inputs
    bool chained;

    const LayerWeights& layer() const { return c.w.draft.layer; }
    const int32_t* step() const { return d.step + first * bk::kStepCount; }
    const int32_t* pos() const { return d.pos + first * c.spec.heads; }
    On side() const { return on(p, kDraftSide); }
    On then(On o) const { return o.starting(chained ? Start::Overlap : Start::After); }
    On start(On o) const { return o.starting(chained ? Start::OverlapInner : Start::After); }   ///< behind a wait
    void fork() const { main().signal(kDraftFork), side().wait(kDraftFork); }
    void join() const { side().signal(kDraftJoin), main().wait(kDraftJoin); }

    void from_token() const;
    void from_streams(On to, const float* streams, void* blocks) const;
    void warm() const;
    void mixer_read() const;
    void keys() const;
    void attention(const void* blocks) const;
    void experts() const;
    void draw(int step, bool goes_on) const;
};

/// The token's side of the input.
void Draft::from_token() const {
    const EmbeddingWeights& e = c.w.embedding;
    const DraftWeights& w = c.w.draft;
    fork();
    start(side()).launch<&bk::iq_embed_rows>(e.type, e.rows, e.row_bytes, d.tokens, rows, c.spec.width, s.embedded, kHere, e.first, e.n_first);
    then(side()).launch<&bk::native_qsa_rms_norm_weighted>(s.embedded, w.embedding_norm, s.embedded, c.spec.width, rows, kEps);
    then(side()).launch<&bk::native_quantize_q8_1>(s.embedded, d.side_blocks, c.spec.width, rows);
    product(then(side()), w.from_embedding, d.side_blocks, d.from_embedding);
}

/// The streams' side, each stream of each row through the same matrix.
void Draft::from_streams(On to, const float* streams, void* blocks) const {
    const Matrix& m = c.w.draft.from_streams;
    to.launch<&bk::native_qsa_rms_norm_weighted>(streams, c.w.draft.streams_norm, d.streams_normed, (int) c.spec.hyper(), rows, kEps);
    for (int at = 0; at < rows * kStreams; at += kDraftColumns) {
        const int n = std::min(kDraftColumns, rows * kStreams - at);
        const int64_t offset = (int64_t) at * c.spec.width;
        to.launch<&bk::native_quantize_q8_1>(d.streams_normed + offset, blocks, c.spec.width, n);
        to.launch<&bk::native_mmvq>(m.type, m.w, blocks, d.from_streams + offset, (int) m.cols, (int) m.rows, n);
    }
}

/// The projections' weights into the card's L2 while the kernels before them run.
void Draft::warm() const {
    const On to = on(p, kDraftWarm);
    main().signal(kDraftWarmFork);
    to.wait(kDraftWarmFork);
    for (const Matrix* m : {&c.w.draft.from_embedding, &layer().attn.k, &layer().attn.v, &layer().attn.out})
        to.launch<&bk::dense_tc_l2_prefetch>(m->w, (size_t) m->bytes);
    to.signal(kDraftWarmJoin);
}

/// Both sides into the streams, and the attention's read of them.
void Draft::mixer_read() const {
    then(main()).launch<&bk::add_streams_broadcast>(d.from_streams, d.from_embedding, s.streams, c.spec.width, kStreams, rows);
    bk::HcFusedArgs h = read(layer().mixer_read, nullptr);
    h.inject_out = s.mixer_inject, h.xq = s.blocks, h.next_early = chained;
    then(main()).launch<&bk::hc_fused_read>(h);
}

/// The rows' keys and values into the cache, beside what follows until join().
void Draft::keys() const {
    const AttentionWeights& w = layer().attn;
    const KvCache& k = c.state.draft_kv;
    fork();
    product(start(side()), w.k, s.blocks, s.k);
    product(then(side()), w.v, s.blocks, s.v);
    bk::QsaDecKvPost a;
    a.kcur = s.k, a.vcur = s.v, a.pos_k = pos(), a.pos_stride = c.spec.heads, a.k_norm = w.k_norm, a.steps = step();
    a.k_q = k.k_codes, a.v_q = k.v_codes, a.k_scale = k.k_scales, a.v_scale = k.v_scales, a.k_pool = k.k, a.v_pool = k.v;
    a.page_table = c.state.pages, a.eps = kEps;
    then(side()).launch<&bk::qsa_dec_kv_post>(a, rows, attention_shapes(c.spec), c.rope);
}

/// The row's query, whose input `blocks` holds, over the last positions of the cache.
void Draft::attention(const void* blocks) const {
    const AttentionWeights& w = layer().attn;
    const bk::QsaShapes a = attention_shapes(c.spec);
    const KvCache& k = c.state.draft_kv;
    product(then(main()), w.q, blocks, s.q_gate);
    bk::QsaDecQPost q;
    q.q_full = s.q_gate, q.qcur = s.q, q.pos_q = pos(), q.q_norm = w.q_norm, q.eps = kEps;
    then(main()).launch<&bk::qsa_dec_q_post>(q, rows, a, c.rope);
    then(main()).launch<&bk::window_ids>(const_cast<int32_t*>(step()), rows, (int) s.chosen_cells, d.cells, s.chosen_cells);
    join();
    bk::QsaAttnPools pools;
    pools.k_pool = k.k, pools.v_pool = k.v, pools.k_q = k.k_codes, pools.v_q = k.v_codes;
    pools.k_scale = k.k_scales, pools.v_scale = k.v_scales, pools.page_table = c.state.pages;
    start(main()).launch<&bk::qsa_dec_attn>(s.q, pools, d.cells, step(), s.chosen_cells, a, s.attn_work, s.attended, rows, kHere,
                                            s.q_gate, s.gated, s.blocks, nullptr);
    product(then(main()), w.out, s.blocks, s.update);
}

/// The feed-forward half: all of the drafter's experts are on the card.
void Draft::experts() const {
    const FfnWeights& w = layer().ffn;
    const int64_t E = c.spec.width, K = c.spec.used;
    then(main()).launch<&bk::hc_fused_read>(ffn_read(layer().ffn_read, w, nullptr));
    fork();
    main().launch<&bk::moe_group_resident>(s.ids, (int) K, (int) K, c.w.draft.experts, (int64_t) c.spec.draft_blob, d.group, d.group_start,
                                           d.group_counts, d.group_dst, d.group_row);
    main().launch<&bk::native_quantize_q8_1>(s.mixed, s.expert_blocks, (int) E, rows);
    main().launch<&bk::native_expert_grouped>(expert_form(c.spec), d.group, d.group_start, d.group_counts, d.group_dst, d.group_row, K, K,
                                              s.expert_blocks, s.expert_work, s.pairs, kHere, 0);
    shared_expert(side(), w);
    join();
    main().launch<&bk::native_moe_combine>(s.pairs, s.share, s.shared, s.update, E, K);
}

/// The head, and its likeliest token as draft `step`; beside it the next step's input from this one's streams.
void Draft::draw(int step, bool goes_on) const {
    bk::HcFusedArgs h = head_read(c.w.draft.head_read);
    h.next_early = true;
    then(main()).launch<&bk::hc_fused_read>(h);
    if (goes_on) {
        fork();
        from_streams(side(), s.streams, d.side_blocks);
    }
    product(overlapping(), c.w.head.m, s.blocks, s.logits);
    overlapping().launch<&bk::sample_greedy_top_prob>(s.logits, rows, c.spec.vocab, nullptr, d.picked, d.chance);
    if (goes_on) join();
    main().launch<&bk::mtp_step_end>(d.picked, d.row + 1, d.tokens, c.io.drafted, step, d.chance, c.io.draft_chances, nullptr, 0, nullptr, nullptr);
}

/// The kept rows' part: all but their keys' and values' join.
void catch_up(const Draft& rows, const float* from) {
    rows.from_token();
    rows.from_streams(rows.main(), from, rows.s.blocks);
    rows.join();
    rows.warm();
    rows.mixer_read();
    rows.keys();
}

}  // namespace

std::string draft_refusal(const Weights& w) {
    const AttentionWeights& a = w.draft.layer.attn;
    for (const Matrix* m : {&w.draft.from_embedding, &w.draft.from_streams, &a.q, &a.k, &a.v, &a.out})
        if (!bk::exl3n::is_type(m->type)) return "the drafter is not of EXL3 matrices, the only ones this engine drafts with";
    return {};
}

Program catch_up_program(const Card& c, const DraftScratch& d, const float* from, int rows) {
    Program p;
    const Draft all{{c, d.s, p, rows}, d, 0, false};
    catch_up(all, from);
    all.join();
    all.main().wait(kDraftWarmJoin);
    return p;
}

Program first_draft_program(const Card& c, const DraftScratch& d, const float* from, int rows, bool goes_on) {
    Program p;
    const Draft all{{c, d.s, p, rows}, d, 0, false}, last{{c, d.s, p, 1}, d, d.s.rows, false};
    catch_up(all, from);
    // the last row's streams, read and injection are the first step's: its keys and values are on their way with the others'
    all.main().launch<&bk::mtp_take_row>(d.s.streams, c.spec.hyper(), d.s.mixer_inject, kStreams, d.s.mixed, c.spec.width, d.row);
    all.main().launch<&bk::native_quantize_q8_1>(d.s.mixed, d.row_blocks, c.spec.width, 1);
    last.attention(d.row_blocks);
    last.experts();
    last.draw(0, goes_on);
    all.main().wait(kDraftWarmJoin);
    return p;
}

Program next_draft_program(const Card& c, const DraftScratch& d, int step, bool goes_on) {
    Program p;
    const Draft one{{c, d.s, p, 1}, d, d.s.rows + step, true};
    one.from_token();
    one.join();
    one.mixer_read();
    one.keys();
    one.attention(d.s.blocks);
    one.experts();
    one.draw(step, goes_on);
    return p;
}

std::vector<int32_t> draft_inputs(const Spec& s, const Settings& set, const std::vector<int32_t>& after, int64_t pos) {
    const size_t rows = (size_t) set.rows, all = rows + (size_t) set.drafts;
    std::vector<int32_t> io((size_t) draft_inputs_size(s, set));
    std::copy(after.begin(), after.end(), io.begin());
    io[rows] = (int32_t) after.size() - 1;
    const auto step = io.begin() + (std::ptrdiff_t) rows + 2, rotary = step + (std::ptrdiff_t) all * bk::kStepCount;
    for (size_t r = 0; r < all; ++r) {
        if (r >= after.size() && r < rows) continue;
        const int64_t at = pos + (int64_t) (r < rows ? r : after.size() - 1 + (r - rows));
        bk::qsa_step_fill(&*step + r * bk::kStepCount, at, attention_shapes(s));
        step[(std::ptrdiff_t) r * bk::kStepCount + 3] = (int32_t) at + 1;   // no selection: every position up to its own
        std::fill_n(rotary + (std::ptrdiff_t) r * s.heads, s.heads, (int32_t) at);
    }
    return io;
}

}  // namespace basalt::qwen4exp
