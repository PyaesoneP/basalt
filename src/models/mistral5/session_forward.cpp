// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mxp = basalt::prefill::mxfp8;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    if (prompt_ && &w == &prompt_->work()) {
        prompt_->stage_tokens(tokens, rows, pos0, stream_);
        return;
    }
    const int slot = (int) (stage_n_++ % kStage);
    cudaEventSynchronize(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The rows of [pos0, pos0 + rows) a picture fills: its encoder rows into each of the streams in place of the token's
// embedding (on the stream, after the embedding), through w.upd. A run of positions whose rows lie one after another in
// RAM is one copy. Whether any of the range is a picture's.
bool Session::has_picture(int64_t pos0, int rows) const {
    if (pictures_ == nullptr) return false;
    for (int64_t i = pos0; i < pos0 + rows && i < (int64_t) pictures_->size(); ++i)
        if ((*pictures_)[(size_t) i] != nullptr) return true;
    return false;
}

void Session::overlay_pictures(Work& w, int64_t pos0, int rows) {
    if (!has_picture(pos0, rows)) return;
    const int E = g_.n_embd;
    const std::vector<const float*>& pr = *pictures_;
    const auto at = [&](int i) { return pos0 + i < (int64_t) pr.size() ? pr[(size_t) (pos0 + i)] : nullptr; };
    for (int i = 0; i < rows;) {
        const float* src = at(i);
        if (src == nullptr) {
            ++i;
            continue;
        }
        int n = 1;
        while (i + n < rows && at(i + n) == src + (size_t) n * E) ++n;
        cudaMemcpyAsync(w.upd + (size_t) i * E, src, (size_t) n * E * 4, cudaMemcpyHostToDevice, stream_);
        replicate_streams(w.upd + (size_t) i * E, n, E, w.streams + (size_t) i * kStreams * E, stream_);
        i += n;
    }
}

// A window of `rows` rows at pos0 (rows <= kRows): its graph by shape, launched once its staging is out.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    if (head > 0 && !head_back(err)) return false;
    Experts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    bool ok = true;
    try {
        const uint64_t key =
            ((uint64_t) ex->off_card() << 62) | ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
        auto it = graphs_.find(key);
        if (has_picture(pos0, rows)) {   // a picture's rows: run direct, the embedding overlaid
            embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
            overlay_pictures(w_, pos0, rows);
            body(w_, rows, head, keys, true);
        } else if (it != graphs_.end()) {
            ok = it->second.launch(stream_, err);
        } else if (direct_.insert(key).second) {   // a shape's first window runs direct
            embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else {
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true);
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) graphs_.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->end_window(rows, drafted_, stream_);
    drafted_ = 0;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_tok_.assign(tokens, tokens + rows);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y) {
    mxp::quantize_tokens(x, rows, m.K, m.K, w.xq, stream_);
    mxp::Product p;
    p.base = m.w;
    p.stride = 0;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = w.xq;
    p.act_rows = rows;
    const bool chunk = rows > kRows;   // a prompt chunk's bounds are staged with it
    p.bounds = chunk ? prompt_->bounds() : dense_bounds_ + 2 * rows;
    p.blk_off = chunk ? prompt_->blocks() : dense_blk_ + 2 * rows;
    p.blocks = mxp::max_blocks(rows, 1);
    p.dst = y;
    p.ld_dst = m.rows;
    mxp::run(p, stream_);
}

void Session::bf16(Work& w, const uint16_t* wt, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (rows > kRows) {   // a prompt chunk: cuBLAS
        prompt_->bf16(wt, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    if (x != w.xb) round_bf16(x, w.xb, (int64_t) rows * K, stream_);   // (w.xb: rounded already)
    for (int r0 = 0; r0 < rows; r0 += 8)   // the GEMV takes 8 rows a launch, each row's bits its own
        bk::bf16_gemv_fp32_mmvf_multi(w.xb + (size_t) r0 * K, K, wt, bk::W16::Bf16, y + (size_t) r0 * ld_y, ld_y, K, n_out,
                                      std::min(8, rows - r0), stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const float* x = w.xa;
    if (window) {   // the projection and the decay inputs read the same rounded rows
        round_bf16(w.xa, w.xb, (int64_t) rows * E, stream_);
        x = w.xb;
    }
    bf16(w, b.gdp.in.w, P, E, x, rows, w.proj, P);
    float* ab = window ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
    bf16(w, b.gdp.ab.w, abw, E, x, rows, ab, abw);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {   // a window leaves the kept state and records its rows
        float* in = rec_in_ + (size_t) b.state * kRows * cc;
        float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
        cudaMemcpy2DAsync(in, (size_t) cc * 4, w.proj, (size_t) P * 4, (size_t) cc * 4, (size_t) rows, cudaMemcpyDeviceToDevice,
                          stream_);
        gdp_conv(in, cc, b.gdp.conv, cst, rows, s, conv, stream_);
        gdp_prep(conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, stream_);   // the records keep the prepared rows
        gdp_scan(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
    } else {        // a chunk's rows are kept as they go
        gdp_conv(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, stream_);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
        gdp_prep(w.conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, stream_);
        gdp_scan(w.conv, ab, abw, st, st, rows, s, w.go, stream_);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, stream_);
    bf16(w, b.gdp.out.w, E, s.out_cols(), w.gn, rows, w.upd, E);
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    mx8(w, s.qkv, x, rows, w.proj);
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, stream_);
    bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, keys_only ? 0 : g_.idx_heads, head_scale, c, w.qf,
                w.qw, stream_);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out) {
    sdsa_keys(w, s, c, x, rows, pos, false);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(keys, 1)));
    for (int r0 = 0; r0 < rows; r0 += pass) {   // the scores' scratch holds a pass
        const int n = std::min(pass, rows - r0);
        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, c, keys, w.scores, keys,
                   stream_);
        idx_topk(w.scores, keys, pos + r0, n, g_.top_k, keys, w.sel, stream_);
        sdsa_attend(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, c, keys, w.attn_scr,
                    w.att + (size_t) r0 * qd, stream_);
    }
    mx8(w, s.out, w.att, rows, out);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the table and those off it through the doorbell, their weighted sum's norm and the projection back.
// moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, float* out) {
    moe_start(w, mw, x, rows);
    moe_finish(w, mw, rows, out);
}

namespace {
bk::RouterArgs router_args(const Geometry& g) {
    bk::RouterArgs ra;
    ra.n_expert = g.n_expert, ra.n_embd = g.n_embd, ra.k = g.n_used, ra.weight_scale = g.routed_scale;
    ra.gate = bk::RouterGate::Sigmoid;
    return ra;
}
}  // namespace

// A prompt chunk's: the router's scores and the latent rows as products (its experts run with its run's, prompt.hpp).
void Session::moe_inputs(Work& w, const MoeWeights& mw, int rows, int32_t* ids, float* rw, void* latq, int64_t latq_rows,
                         int64_t row0) {
    const int E = g_.n_embd, LT = g_.n_latent;
    read_norm(w.streams, mw.read, mw.norm, g_.rms_eps, rows, E, w.xr, stream_);
    bf16(w, mw.router.w, g_.n_expert, E, w.xr, rows, w.rlog, g_.n_expert);
    bk::router_select(w.rlog, mw.bias, rows, router_args(g_), ids, rw, stream_);
    bf16(w, mw.lat_down.w, LT, E, w.xr, rows, w.lat, LT);
    mxp::quantize_tokens_at(w.lat, rows, LT, LT, latq, latq_rows, row0, stream_);
}

// A window's (kRows rows at most).
void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows) {
    const int LT = g_.n_latent, E = g_.n_embd;
    const bk::RouterArgs ra = router_args(g_);
    round_bf16(x, w.xb, (int64_t) rows * E, stream_);   // the router and the latent projection read the same rows
    bk::router_bf16(w.xb, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, stream_);
    bf16(w, mw.lat_down.w, LT, E, w.xb, rows, w.lat, LT);
    Experts& ex = *m_.experts();
    if (ex.off_card()) {
        // The copy first: it derives its split from the ids alone (the router is done), so it can run beside the
        // plan, the ring and the card's own pairs below - every kernel of hiding time counts (the join is at the
        // finish). The plan makes the same derivation on this stream and writes the live table the ring reads.
        if (ex.staged()) ex.stage_copy(mw.layer, w.ids, rows, stream_);
        if (ex.staged()) ex.stage_plan(mw.layer, w.ids, rows, stream_);
        ex.ring(mw.layer, rows, w.lat, w.ids, stream_);
    }
    ex.log(mw.layer, log_at_, rows, w.ids, stream_);   // after the ring: the pool starts first
    if (ex.card_slots() > 0) card_experts(w, mw, rows);
}

void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, float* out) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (rows > 1 && rows <= kRows && m_.experts()->staged() && m_.experts()->off_card()) {
        m_.experts()->stage_join(stream_);   // the copies have landed (they ran beside the card's pairs, the mixer and the shared expert)
        staged_experts(w, mw, rows);
    }
    if (rows <= kRows && m_.experts()->off_card()) m_.experts()->merge(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's experts on the card: the pairs masked to them, sorted by expert, the W4A8 products on the FP8 block-scaled
// tensor cores (the experts' MXFP4 widened to E4M3), the routed ReLU^2 between them. The pairs off the card keep the rows
// the merge writes. The staged share's pairs are masked by the plan's kinds (staged_experts, at the finish, once
// their copies have landed); the card's own pairs mask by the VRAM table alone, so this product never waits on a copy.
void Session::card_experts(Work& w, const MoeWeights& mw, int rows) {
    const Experts& ex = *m_.experts();
    mask_off_card(w.ids, rows * g_.n_used, ex.tab(mw.layer), w.ex_ids, stream_);
    grouped_experts(w, rows, ex.tab(mw.layer));
}

// The staged share's pairs: masked by the plan's kinds, computed from staging through the live table (the caller
// waited for the copies first, stage_join).
void Session::staged_experts(Work& w, const MoeWeights& mw, int rows) {
    const Experts& ex = *m_.experts();
    mask_staged(w.ids, ex.stage_kind(), rows * g_.n_used, w.ex_ids, stream_);
    grouped_experts(w, rows, ex.live_tab(mw.layer));
}

// The masked pairs in w.ex_ids, sorted by expert and computed by the W4A8 products, their blobs from `blobs`: the VRAM
// table for the card's pairs, the live table (written by this window's stage_plan) for the staged ones.
void Session::grouped_experts(Work& w, int rows, const unsigned long long* blobs) {
    const int NE = g_.n_expert, k = g_.n_used, LT = g_.n_latent, F = g_.n_ff_exp, P = rows * k;
    bk::moe_sort(w.ex_ids, rows, k, NE, w.ex_sort, w.ex_bounds, w.ex_tok, w.ex_dst, w.ex_exp, stream_);
    mxp::plan_blocks(w.ex_bounds, NE, w.ex_blk, stream_);
    mxp::quantize_tokens(w.lat, rows, LT, LT, w.ex_xq, stream_);
    mxp::Product up;
    up.blobs = blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = w.ex_xq;
    up.act_rows = rows;
    up.bounds = w.ex_bounds;
    up.blk_off = w.ex_blk;
    up.blocks = mxp::max_blocks(P, NE);
    up.ids = w.ex_tok;
    up.dst = w.ex_h;
    up.ld_dst = F;
    up.w_mxfp4 = true;
    mxp::run(up, stream_);
    relu2_routed(w.ex_h, w.ex_h, (int64_t) P * F, g_.clamp, stream_);
    mxp::quantize_tokens(w.ex_h, P, F, F, w.ex_hq, stream_);
    mxp::Product dn = up;
    dn.w_off = (size_t) F * (LT / 32) * 17;   // the blob's down half follows its up half
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = w.ex_hq;
    dn.act_rows = P;
    dn.ids = nullptr;
    dn.dst_ids = w.ex_dst;
    dn.dst = w.ex_rows;
    dn.ld_dst = LT;
    mxp::run(dn, stream_);
}

// The shared expert, a dense MLP: MXFP8 up, the reference's BF16 ReLU^2, MXFP8 down.
void Session::dense_ffn(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* out) {
    mx8(w, up, x, rows, w.ffh);
    relu2_dense(w.ffh, w.ffh, (int64_t) rows * up.rows, g_.clamp, stream_);
    mx8(w, down, w.ffh, rows, out);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into w.hn (and the session's tap with `window`), the head over the last `head` rows into the logits.
// One block over `rows` rows of w.streams (positions staged): the routed experts read their input before the mixer.
void Session::block(Work& w, const BlockWeights& b, int rows, int64_t keys, bool window, const Routed* routed) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    if (b.b.kind == Kind::Mlp) {
        read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
        dense_ffn(w, b.up, b.down, w.xf, rows, w.upd);
        write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_);
        return;
    }
    if (b.moe.layer >= 0 && !routed) {
        read_norm(w.streams, b.moe.read, b.moe.norm, eps, rows, E, w.xr, stream_);
        moe_start(w, b.moe, w.xr, rows);
    }
    read_norm(w.streams, b.attn.read, b.attn_norm, eps, rows, E, w.xa, stream_);
    if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window);
    else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd);
    write_streams(w.streams, w.upd, b.attn.write, b.attn.retain, g_.max_forget, rows, E, stream_);
    if (b.moe.layer < 0) return;
    read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
    dense_ffn(w, b.moe.sh_up, b.moe.sh_down, w.xf, rows, w.upd);
    if (routed) {   // as moe_finish combines a chunk's pairs
        latent_combine(routed->pairs, routed->rw, rows, g_.n_used, g_.n_latent, b.moe.lat_norm, eps, w.latn, stream_);
        bf16(w, b.moe.lat_up.w, E, g_.n_latent, w.latn, rows, w.routed, E);
    } else {
        moe_finish(w, b.moe, rows, w.routed);
    }
    add(w.routed, w.upd, w.upd, (int64_t) rows * E, stream_);
    write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_);
}

void Session::body(Work& w, int rows, int head, int64_t keys, bool window) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (const BlockWeights& b : m_.blocks()) block(w, b, rows, keys, window);
    read_norm(w.streams, m_.readout(), m_.output_norm(), eps, rows, E, w.hn, stream_);
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head > 0) bf16(w, m_.head().w, g_.n_vocab, E, w.hn + (size_t) (rows - head) * E, head, logits_, g_.n_vocab);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        stream_);
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, stream_);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
