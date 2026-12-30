// src/models/mistral5/next/calc/forward.cpp - see forward.hpp.
#include "models/mistral5/next/calc/forward.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/blas.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/next/calc/experts_product.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::mistral5 {

namespace bk = basalt::kernels;
namespace mxp = basalt::prefill::mxfp8;
using next::on;
using next::Program;

void Forward::embed(const std::vector<Overlay>& pictures) const {
    const int64_t E = c.spec.width;
    main().launch<&embed_streams>(c.w.embedding, s.tokens, rows, c.spec.width, s.streams);
    for (const Overlay& o : pictures) {
        float* at = s.update + o.pos * E;
        main().copy(at, o.from, (size_t) (o.rows * E) * 4, next::Way::HostToCard);
        main().launch<&replicate_streams>(at, o.rows, c.spec.width, s.streams + o.pos * kStreams * E);
    }
}

void Forward::mx8(const Mx8& m, const float* x, float* y) const {
    main().launch<&mxp::quantize_tokens>(x, rows, m.cols, m.cols, s.planes);
    mxp::Product q;
    q.base = m.w;
    q.w_rows = m.rows, q.w_cols = m.cols;
    q.n = 1;
    q.act = s.planes, q.act_rows = rows;
    q.bounds = c.state.bounds + 2 * rows, q.blk_off = c.state.blocks + 2 * rows;
    q.blocks = mxp::max_blocks(rows, 1);
    q.dst = y, q.ld_dst = m.rows;
    main().launch<&mxp::run>(q);
}

void Forward::product(const Bf16& m, const uint16_t* packed, float* y) const {
    bk::Gemm g;
    g.blas = s.blas;
    g.ta = true;
    g.m = (int) m.rows, g.n = rows, g.k = (int) m.cols;
    g.a = m.w, g.lda = (int) m.cols;
    g.b = packed, g.ldb = (int) m.cols;
    g.c = y, g.ldc = (int) m.rows;
    main().launch<&bk::gemm>(g);
}

void Forward::bf16_rounded(const Bf16& m, float* y) const {
    constexpr int kLaunchRows = 8;
    for (int r = 0; r < rows; r += kLaunchRows)
        main().launch<&bk::bf16_gemv_fp32_mmvf_multi>(s.rounded + r * m.cols, m.cols, m.w, bk::W16::Bf16, y + r * m.rows, m.rows,
                                                      m.cols, m.rows, std::min(kLaunchRows, rows - r));
}

void Forward::bf16(const Bf16& m, const float* x, float* y) const {
    if (s.blas != nullptr && rows > kRows) {
        main().launch<&round_bf16_pack>(x, s.packed, rows * m.cols);
        return product(m, s.packed, y);
    }
    main().launch<&round_bf16>(x, s.rounded, rows * m.cols);
    bf16_rounded(m, y);
}

void Forward::dense(const Mx8& up, const Mx8& down, const float* x, float* y) const {
    mx8(up, x, s.hidden);
    main().launch<&relu2_dense>(s.hidden, s.hidden, rows * up.rows, c.spec.clamp);
    mx8(down, s.hidden, y);
}

void Forward::delta_product(const BlockWeights& b, bool window) const {
    const GdpShape& g = c.spec.gdp;
    const int64_t cols = g.conv_cols(), betas = c.spec.gdp_betas(), at = b.block.state, P = b.gdp.in.rows;
    const State& st = c.state;
    float *state = st.gdp + at * c.spec.gdp_state(), *tail = st.tail + at * c.spec.gdp_tail();
    float* step = window ? st.rec_betas + at * kRows * betas : s.betas;
    if (window) {   // both products read the same rounded rows
        main().launch<&round_bf16>(s.mix_in, s.rounded, (int64_t) rows * c.spec.width);
        bf16_rounded(b.gdp.in, s.proj);
        bf16_rounded(b.gdp.betas, step);
        float *in = st.rec_in + at * kRows * cols, *conv = st.rec_conv + at * kRows * cols;
        main().copy2d(in, (size_t) cols * 4, s.proj, (size_t) P * 4, (size_t) cols * 4, (size_t) rows);
        main().launch<&gdp_conv>(in, cols, b.gdp.conv, tail, rows, g, conv);
        main().launch<&gdp_prep>(conv, step, betas, b.gdp.a_log, b.gdp.dt_bias, rows, g);
        main().launch<&gdp_scan>(conv, step, betas, state, st.gdp_after + at * c.spec.gdp_state(), rows, g, s.gdp_out);
    } else {        // a prompt's rows are all kept
        bf16(b.gdp.in, s.mix_in, s.proj);
        bf16(b.gdp.betas, s.mix_in, step);
        main().launch<&gdp_conv>(s.proj, P, b.gdp.conv, tail, rows, g, s.conv);
        main().launch<&gdp_conv_commit>(s.proj, P, 0, tail, 1, rows, g);
        main().launch<&gdp_prep>(s.conv, step, betas, b.gdp.a_log, b.gdp.dt_bias, rows, g);
        main().launch<&gdp_scan>(s.conv, step, betas, state, state, rows, g, s.gdp_out);
    }
    main().launch<&gdp_gate_norm>(s.gdp_out, s.proj + cols, P, b.gdp.norm, c.spec.eps, rows, g, s.gdp_norm);
    bf16(b.gdp.out, s.gdp_norm, s.update);
}

void Forward::attention_keys(const AttentionWeights& a, const SdsaCache& cache, const float* x, bool queries) const {
    const Spec& m = c.spec;
    mx8(a.qkv, x, s.proj);
    main().launch<&kv_store>(s.proj + m.q_cols(), s.proj + m.q_cols() + m.head_dim, a.qkv.rows, s.pos, rows, cache);
    bf16(a.idx_kw, x, s.idx_kw);
    if (queries) {
        main().launch<&bk::layernorm_rows>(x, a.q_norm, a.q_bias, rows, m.width, m.idx_eps, s.idx_in);
        mx8(a.idx_q, s.idx_in, s.idx_q);
    }
    const float scale = 1.0f / (std::sqrt((float) m.idx_dim) * std::sqrt((float) m.idx_heads));
    main().launch<&idx_prepare>(s.idx_q, s.idx_kw, a.idx_kw.rows, a.k_norm, a.k_bias, m.idx_eps, s.pos, rows,
                                queries ? m.idx_heads : 0, scale, cache, s.idx_qf, s.idx_qw);
}

void Forward::attention(const AttentionWeights& a, const SdsaCache& cache, const float* x, int64_t keys, float* y) const {
    const Spec& m = c.spec;
    attention_keys(a, cache, x, true);
    const float scale = 1.0f / std::sqrt((float) m.head_dim);
    const int pass = (int) std::clamp<int64_t>(s.score_cap / std::max<int64_t>(keys, 1), 1, s.rows);
    for (int r = 0; r < rows; r += pass) {   // the scores' room holds a pass
        const int n = std::min(pass, rows - r);
        main().launch<&idx_scores>(s.idx_qf + (int64_t) r * m.idx_heads * m.idx_dim, s.idx_qw + (int64_t) r * m.idx_heads, s.pos + r,
                                   n, m.idx_heads, m.top_k, cache, keys, s.scores, keys);
        main().launch<&idx_topk>(s.scores, keys, s.pos + r, n, m.top_k, keys, s.chosen);
        main().launch<&sdsa_attend>(s.proj + r * a.qkv.rows, a.qkv.rows, s.pos + r, s.chosen, n, m.heads, m.top_k, scale, cache, keys,
                                    s.attn, s.attended + r * m.q_cols());
    }
    mx8(a.out, s.attended, y);
}

bk::RouterArgs router_args(const Spec& m) {
    bk::RouterArgs a;
    a.n_expert = m.experts, a.n_embd = m.width, a.k = m.used, a.weight_scale = m.route_scale;
    a.gate = bk::RouterGate::Sigmoid;
    return a;
}

/// The pairs s.sorted.mine names, computed from the blobs of `blobs` into s.pairs.
void Forward::sorted_pairs(const unsigned long long* blobs) const {
    const Spec& m = c.spec;
    const Scratch::Sorted& o = s.sorted;
    const int P = rows * m.used;
    main().launch<&bk::moe_sort>(o.mine, rows, m.used, m.experts, o.scratch, o.bounds, o.row, o.to, o.expert);
    main().launch<&mxp::plan_blocks>(o.bounds, m.experts, o.blocks);
    main().launch<&mxp::quantize_tokens>(s.latent, rows, m.latent, m.latent, o.in);
    const mxp::Product up = experts_up(m, blobs, {o.bounds, o.blocks, P}, o.in, rows, o.row, o.hidden);
    main().launch<&mxp::run>(up);
    main().launch<&relu2_routed>(o.hidden, o.hidden, (int64_t) P * m.expert_ff, m.clamp);
    main().launch<&mxp::quantize_tokens>(o.hidden, P, m.expert_ff, m.expert_ff, o.mid);
    main().launch<&mxp::run>(experts_down(m, up, o.mid, P, o.to, s.pairs));
}

void Forward::experts_begin(const ExpertWeights& m, int log_row) const {
    const Spec& sp = c.spec;
    const ExpertTables& t = c.experts;
    const int64_t at = (int64_t) m.layer * sp.experts;
    const unsigned long long *card = t.card + at, *live = c.use.staged ? t.live + at : card;
    main().launch<&round_bf16>(s.moe_in, s.rounded, (int64_t) rows * sp.width);   // the router and the projection read the same rows
    main().launch<&bk::router_bf16>(s.rounded, m.router.w, m.bias, rows, router_args(sp), s.route, s.ids, s.share);
    bf16_rounded(m.down, s.latent);
    if (c.use.off_card) {
        if (c.use.staged) {
            // The copy goes first: it and the plan derive the same split from the ids alone, so it runs beside everything
            // up to its join. One row stages nothing: its pool time is one expert's, which fewer jobs do not shorten.
            const next::On side = on(p, kStage);
            if (rows > 1) {
                main().signal(kStageFork);
                side.wait(kStageFork);
                side.launch<&moe_stage_copy>(s.ids, rows, sp.used, sp.experts, card, t.ram + at, t.share, t.staging, t.stride,
                                             (int64_t) sp.blob_bytes, 8);
            }
            side.signal(kStageJoin);
            main().launch<&moe_stage_plan>(s.ids, rows, sp.used, sp.experts, card, t.ram + at, rows > 1 ? t.share : t.no_share,
                                           t.live + at, t.staging, t.stride, t.kind);
        }
        main().launch<&moe_ring>(s.ids, rows, sp.used, live, s.latent, sp.latent, m.layer, t.rows_out, t.ids_out, t.bell, t.ticket);
    }
    main().copy(t.log + (int64_t) m.layer * kMoePairs + (int64_t) log_row * sp.used, s.ids, (size_t) rows * sp.used * 4);
    if (!c.use.on_card) return;
    main().launch<&mask_off_card>(s.ids, rows * sp.used, card, s.sorted.mine);
    sorted_pairs(card);
}

void Forward::combine(const ExpertWeights& m, const float* pairs, const float* share) const {
    main().launch<&latent_combine>(pairs, share, rows, c.spec.used, c.spec.latent, m.latent_norm, c.spec.eps, s.latent_sum);
    bf16(m.up, s.latent_sum, s.routed);
}

void Forward::experts_end(const ExpertWeights& m) const {
    const ExpertTables& t = c.experts;
    const int64_t at = (int64_t) m.layer * c.spec.experts;
    if (c.use.off_card) {
        const unsigned long long* live = (c.use.staged ? t.live : t.card) + at;
        if (c.use.staged && rows > 1) {
            main().wait(kStageJoin);
            main().launch<&mask_staged>(s.ids, t.kind, rows * c.spec.used, s.sorted.mine);
            sorted_pairs(live);
        }
        main().launch<&moe_merge>(s.ids, rows, c.spec.used, live, t.pairs_in, s.pairs, c.spec.latent, t.bell, t.ticket);
    }
    combine(m, s.pairs, s.share);
}

void Forward::block(const BlockWeights& b, int64_t keys, bool window, const float* pairs, const float* share) const {
    const int E = c.spec.width;
    const float eps = c.spec.eps, forget = c.spec.max_forget;
    const auto read = [&](const float* logits, const float* norm, float* out) {
        main().launch<&read_norm>(s.streams, logits, norm, eps, rows, E, out);
    };
    const auto write = [&](const Ports& to) {
        main().launch<&write_streams>(s.streams, s.update, to.write, to.retain, forget, rows, E);
    };
    if (b.block.mixer == Mixer::None) {
        read(b.ff.read, b.ff_norm, s.ff_in);
        dense(b.up, b.down, s.ff_in, s.update);
        return write(b.ff);
    }
    const bool moe = b.moe.layer >= 0;
    if (moe && pairs == nullptr) {   // the experts read the streams before the mixer, so the CPU works beside it
        read(b.moe.read, b.moe.norm, s.moe_in);
        experts_begin(b.moe, 0);
    }
    read(b.mixer.read, b.mixer_norm, s.mix_in);
    if (b.block.mixer == Mixer::DeltaProduct) delta_product(b, window);
    else attention(b.attn, c.state.caches[(size_t) b.block.state], s.mix_in, keys, s.update);
    write(b.mixer);
    if (!moe) return;
    read(b.ff.read, b.ff_norm, s.ff_in);
    dense(b.moe.shared_up, b.moe.shared_down, s.ff_in, s.update);
    if (pairs != nullptr) combine(b.moe, pairs, share);
    else experts_end(b.moe);
    main().launch<&add>(s.routed, s.update, s.update, (int64_t) rows * E);
    write(b.ff);
}

void Forward::final_norm() const {
    main().launch<&read_norm>(s.streams, c.w.readout, c.w.final_norm, c.spec.eps, rows, c.spec.width, s.final);
}

std::vector<Overlay> overlays_in(const std::vector<Overlay>& all, int64_t pos, int rows, int width) {
    std::vector<Overlay> in;
    for (const Overlay& o : all) {
        const int64_t a = std::max(o.pos, pos), b = std::min(o.pos + o.rows, pos + rows);
        if (a < b) in.push_back({a - pos, (int) (b - a), o.from + (a - o.pos) * width});
    }
    return in;
}

Program window_program(const Card& c, const Scratch& s, int rows, int heads, int64_t keys, const std::vector<Overlay>& pictures) {
    Program p;
    const Forward f{c, s, p, rows};
    f.embed(pictures);
    for (const BlockWeights& b : c.w.blocks) f.block(b, keys, true);
    f.final_norm();
    f.main().copy(c.state.finals, s.final, (size_t) rows * c.spec.width * 4);
    if (heads > 0) Forward{c, s, p, heads}.bf16(c.w.head, s.final + (int64_t) (rows - heads) * c.spec.width, c.state.logits);
    return p;
}

uint64_t window_key(int rows, int heads, int64_t keys, bool off_card) {
    return (uint64_t) off_card << 62 | (uint64_t) keys << 16 | (uint64_t) heads << 8 | (uint64_t) rows;
}
uint64_t draft_key(int step, bool off_card) { return 1ull << 63 | (uint64_t) off_card << 62 | (uint64_t) step; }

void call_inputs(const int32_t* tokens, int rows, int64_t pos, int64_t room, int32_t* io) {
    std::copy_n(tokens, rows, io);
    for (int r = -1; r < rows; ++r) io[room + 1 + r] = (int32_t) (pos + r);
}

std::vector<int32_t> draft_inputs(int32_t anchor, int64_t pos) {
    std::vector<int32_t> in;
    for (int j = 0; j < kMaxDrafts; ++j) in.push_back((int32_t) (pos - 1 + j));
    in.push_back(anchor);
    return in;
}

Program draft_program(const Card& c, const DraftState& d, int step, int64_t context) {
    Program p;
    Scratch s = d.s;
    s.pos = d.pos + step;
    const Forward f{c, s, p, 1};
    const next::On main = f.main();
    const DraftWeights& w = c.w.draft;
    const int E = c.spec.width;
    const float eps = c.spec.eps;
    const auto norm = [&](const float* x, const float* by, float* out) { main.launch<&bk::rms_norm_rows>(x, by, 1, E, eps, out); };
    main.launch<&embed_rows>(c.w.embedding, d.tokens + step, 1, E, s.mix_in);
    main.launch<&mtp_concat>(s.mix_in, step == 0 ? d.state : s.final, w.embed_norm, w.state_norm, eps, 1, E, d.joined);
    f.mx8(w.in, d.joined, d.in);
    norm(d.in, w.moe.norm, s.moe_in);
    norm(d.in, w.mixer_norm, s.mix_in);
    f.attention(w.attn, c.state.draft_cache, s.mix_in, context, s.update);
    main.launch<&add>(d.in, s.update, d.mixed, E);
    norm(d.mixed, w.ff_norm, s.ff_in);
    f.dense(w.moe.shared_up, w.moe.shared_down, s.ff_in, s.update);
    f.experts_begin(w.moe, step);
    f.experts_end(w.moe);
    main.launch<&add>(s.routed, s.update, s.update, E);
    main.launch<&add>(s.update, d.mixed, s.update, E);
    norm(s.update, w.norm, s.final);
    f.bf16(c.w.head, s.final, d.logits);
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    main.launch<&bk::sample_tokens>(d.logits, 1, c.spec.vocab, nullptr, 0, greedy, d.tokens + step + 1);
    main.launch<&bk::row_logprobs>(d.logits, 1, c.spec.vocab, d.tokens + step + 1, 0, d.logprobs + step * bk::kLogprobStride,
                                   d.logprob_scratch);
    return p;
}

void draft_keys(const Card& c, const Scratch& call, const Scratch& one, const float* finals, int kept, bool before, Program& p) {
    const DraftWeights& w = c.w.draft;
    const int E = c.spec.width;
    const auto rows = [&](Scratch s, const int32_t* tokens, const int32_t* pos, const float* states, int n) {
        s.pos = const_cast<int32_t*>(pos);
        const Forward f{c, s, p, n};
        f.main().launch<&embed_rows>(c.w.embedding, tokens, n, E, s.moe_in);
        f.main().launch<&mtp_concat>(s.moe_in, states, w.embed_norm, w.state_norm, c.spec.eps, n, E, s.hidden);
        f.mx8(w.in, s.hidden, s.ff_in);
        f.main().launch<&bk::rms_norm_rows>(s.ff_in, w.mixer_norm, n, E, c.spec.eps, s.mix_in);
        f.attention_keys(w.attn, c.state.draft_cache, s.mix_in, false);
    };
    if (before) rows(one, call.tokens, call.pos - 1, c.state.last, 1);
    if (kept > 1) rows(call, call.tokens + 1, call.pos, finals, kept - 1);
    on(p).copy(c.state.last, finals + (int64_t) (kept - 1) * E, (size_t) E * 4);
}

Program reset_program(const Card& c) {
    Program p;
    on(p).fill(c.state.gdp, 0, (size_t) (c.spec.gdp_layers * c.spec.gdp_state()) * 4);
    on(p).fill(c.state.tail, 0, (size_t) (c.spec.gdp_layers * c.spec.gdp_tail()) * 4);
    return p;
}

Program settle_program(const Card& c, const Scratch& window, const Scratch& draft, int rows, int kept, bool before) {
    Program p;
    const State& st = c.state;
    const GdpShape& g = c.spec.gdp;
    const int64_t cols = g.conv_cols(), betas = c.spec.gdp_betas(), state = c.spec.gdp_state();
    if (kept == rows) {
        on(p).copy(st.gdp, st.gdp_after, (size_t) (c.spec.gdp_layers * state) * 4);
    } else {
        for (int64_t l = 0; l < c.spec.gdp_layers; ++l)
            on(p).launch<&gdp_scan>(st.rec_conv + l * kRows * cols, st.rec_betas + l * kRows * betas, betas, st.gdp + l * state,
                                    st.gdp + l * state, kept, g, nullptr);
    }
    on(p).launch<&gdp_conv_commit>(st.rec_in, cols, kRows * cols, st.tail, c.spec.gdp_layers, kept, g);
    if (draft.rows > 0) draft_keys(c, window, draft, st.finals, kept, before, p);
    return p;
}

Program state_program(const Card& c, uint8_t* ram, bool drafts, bool out) {
    Program p;
    const auto part = [&](float* card, int64_t floats) {
        const size_t bytes = (size_t) floats * 4;
        if (out) on(p).copy(ram, card, bytes, next::Way::CardToHost);
        else on(p).copy(card, ram, bytes, next::Way::HostToCard);
        ram += bytes;
    };
    part(c.state.gdp, c.spec.gdp_layers * c.spec.gdp_state());
    part(c.state.tail, c.spec.gdp_layers * c.spec.gdp_tail());
    if (drafts) part(c.state.last, c.spec.width);
    return p;
}

std::vector<int32_t> routed_experts(const Spec& s, int live, const int32_t* log, int rows, int drafts) {
    std::vector<int32_t> routed;
    for (int l = 0; l < live; ++l)
        for (int i = 0; i < (l < s.moe_layers ? rows : drafts) * s.used; ++i)
            if (const int32_t e = log[l * kMoePairs + i]; e >= 0 && e < s.experts) routed.push_back(l * s.experts + e);
    return routed;
}

void dense_bounds(int rows, std::vector<int32_t>& bounds, std::vector<int32_t>& blocks) {
    for (int r = 0; r <= rows; ++r) {
        bounds.insert(bounds.end(), {0, r});
        blocks.insert(blocks.end(), {0, (r + mxp::kBlockTokens - 1) / mxp::kBlockTokens});
    }
}

}  // namespace basalt::mistral5
