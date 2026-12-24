// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt reads: layer by layer through the prompt path
// (prompt.hpp), a short read or a short tail in windows of kRows rows through the decode forward.
#include "models/mistral5/session_internal.hpp"

#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::models::mistral5 {

namespace {
// A read goes through the prompt path from this many rows: each MoE pass copies a whole layer of experts into the card
// (1.7 GB, some 70 ms from RAM), the time of a few windows' worth of rows read in windows.
constexpr int kLayersFrom = 256;

// A layer's cache back as it was once its pass is launched, on every way out.
struct Restore {
    SdsaCache* c;
    SdsaCache home;
    ~Restore() {
        if (c) *c = home;
    }
};
}  // namespace

// The attention rows of positions [from, to) between where `c` keeps them and `stage` (rows by position), on the stream.
void Session::kv_copy(const SdsaCache& c, uint8_t* stage, int64_t from, int64_t to, bool in) {
    const size_t rb = kv_row_bytes(c.fmt);
    const auto part = [&](int64_t a, int64_t b, uint8_t* at, cudaMemcpyKind kind) {
        if (a >= b) return;
        uint8_t* s = stage + (size_t) a * rb;
        cudaMemcpyAsync(in ? s : at, in ? at : s, (size_t) (b - a) * rb, kind, stream_);
    };
    const int64_t mid = std::clamp(c.card_rows, from, to);
    part(from, mid, c.kv + (size_t) from * rb, cudaMemcpyDeviceToDevice);
    if (mid < to)
        part(mid, to, c.kv_host + (size_t) (mid - c.card_rows) * rb, in ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost);
}

bool Session::layer_read(int64_t n) const { return prompt_ != nullptr && n >= kLayersFrom; }

// The stops inside [pos0, pos0 + n) (the read's end is the live state), each with a pinned copy of the running state;
// the held copies are dropped (a stop's copy holds only once the read is through).
bool Session::snap_prepare(int64_t pos0, int64_t n, std::vector<int64_t>& inside, std::string& err) {
    for (Snap& s : snaps_) s.at = -1;
    inside.clear();
    for (int64_t p : stops_)
        if (p > pos0 && p < pos0 + n) inside.push_back(p);
    std::sort(inside.begin(), inside.end());
    inside.erase(std::unique(inside.begin(), inside.end()), inside.end());
    while (snaps_.size() < inside.size()) {
        Snap s;
        if (cudaHostAlloc((void**) &s.host, running_bytes(), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot pin a checkpoint's running state for the read";
            return false;
        }
        snaps_.push_back(s);
    }
    return true;
}

// `n` rows at pos0 in groups of the path's group rows, each block by block over its chunks: the DeltaProduct states and
// the caches advance chunk after chunk in every layer, the MTP block's caches take the rows whose next token is known,
// the conversation stands at pos0 + n.
bool Session::read_layers(const int32_t* tokens, int n, int64_t pos0, const model::PrefillRequest& req, std::string& err) {
    PromptPath& pp = *prompt_;
    if (!pp.begin_read(stream_, err)) return false;
    // the loan goes back on every way out: the tier's experts are read into its slots again
    const bool ok = read_lent(tokens, n, pos0, req, err);
    std::string e2;
    if (!pp.end_read(stream_, e2) && ok) {
        err = e2;
        return false;
    }
    return ok;
}

bool Session::read_lent(const int32_t* tokens, int n, int64_t pos0, const model::PrefillRequest& req, std::string& err) {
    PromptPath& pp = *prompt_;
    Work& w = pp.work();
    const int E = g_.n_embd, R = pp.rows();
    const std::vector<BlockWeights>& blocks = m_.blocks();
    std::vector<int> moe_after((size_t) blocks.size() + 1, -1);   // the next MoE layer from block i on
    for (int i = (int) blocks.size() - 1; i >= 0; --i)
        moe_after[(size_t) i] = blocks[(size_t) i].moe.layer >= 0 ? blocks[(size_t) i].moe.layer : moe_after[(size_t) i + 1];
    const auto t0 = std::chrono::steady_clock::now();
    const double wait0 = pp.wait_s();
    const uint64_t in0 = pp.bytes_in();
    const int64_t cached0 = pp.cached(), missing0 = pp.missing();
    // the stops: chunks end there, and each layer's state is copied out as its pass leaves one
    std::vector<int64_t> stops;
    if (!snap_prepare(pos0, n, stops, err)) return false;
    const GdpShape& gsh = g_.gdp;
    const size_t sf = (size_t) gsh.heads * kGdpV * kGdpK, cf = (size_t) (gsh.conv - 1) * gsh.conv_cols();
    const size_t conv_at = gs_floats_, h_at = gs_floats_ + (size_t) g_.gdp_layers() * cf;
    const auto stop_of = [&](int64_t p) {
        const auto it = std::lower_bound(stops.begin(), stops.end(), p);
        return it != stops.end() && *it == p ? (int) (it - stops.begin()) : -1;
    };
    const int max_chunks = (int) (pp.group() / R);
    const int k = g_.n_used, rc = pp.run_chunks();
    std::vector<int> lens;
    std::vector<int64_t> offs;
    try {
        for (int64_t a = 0; a < n;) {
            // the group's chunks: R rows each, cut at the stops, as many as its slots hold
            lens.clear();
            offs.clear();
            int64_t gn = 0;
            for (size_t k = std::lower_bound(stops.begin(), stops.end(), pos0 + a + 1) - stops.begin();
                 (int) lens.size() < max_chunks && a + gn < n;) {
                int64_t end = std::min<int64_t>(a + gn + R, n);
                if (k < stops.size() && stops[k] - pos0 <= end) end = stops[k++] - pos0;
                offs.push_back(gn);
                lens.push_back((int) (end - a - gn));
                gn = end - a;
            }
            const int chunks = (int) lens.size();
            const int64_t at = pos0 + a;
            pp.group_begin(tokens + a, lens, at, stream_);
            // a MoE block's experts' inputs into stash `which` as chunk c's rows leave the pass before (a short chunk's
            // experts run with it, as a window's do)
            const auto next_inputs = [&](const BlockWeights& nb, int which, int c, int rows) {
                int32_t* ids = pp.choices(which) + (size_t) offs[(size_t) c] * k;
                if (rows <= kRows) {
                    cudaMemsetAsync(ids, 0xFF, (size_t) rows * k * 4, stream_);
                    return;
                }
                const int r0 = c / rc * rc;
                moe_inputs(w, nb.moe, rows, ids, pp.weights(which) + (size_t) offs[(size_t) c] * k, pp.latents(which, c / rc),
                           pp.run_rows(), offs[(size_t) c] - offs[(size_t) r0]);
            };
            if (blocks[0].moe.layer >= 0)   // the first block's: its embedded rows
                for (int c = 0; c < chunks; ++c) {
                    const int rows = lens[(size_t) c];
                    pp.chunk_begin(c, rows, stream_);
                    embed_streams(m_.embedding(), w.io, rows, E, w.streams, stream_);
                    overlay_pictures(w, at + offs[(size_t) c], rows);
                    next_inputs(blocks[0], 0, c, rows);
                }
            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                const BlockWeights& b = blocks[bi];
                const bool last = bi + 1 == blocks.size();
                const BlockWeights* nb = !last && blocks[bi + 1].moe.layer >= 0 ? &blocks[bi + 1] : nullptr;
                if (b.moe.layer >= 0) {
                    // the stager then reads the next MoE layer: this group's, or the next group's first
                    int next = moe_after[bi + 1];
                    if (next < 0 && a + gn < n) next = moe_after[0];
                    if (!pp.layer_begin(b.moe.layer, next, err)) return false;
                }
                // --kv-resident: the pass reads the layer's rows on the card, from a whole copy (its chunks choose the same
                // rows thousands of times over), and the group's new rows go back where they are kept
                SdsaCache* const kept = b.b.kind == Kind::Sdsa && pp.kv_stage() ? &caches_[(size_t) b.state] : nullptr;
                const SdsaCache home = kept ? *kept : SdsaCache{};
                if (kept) {
                    kv_copy(home, pp.kv_stage(), 0, at, true);
                    kept->kv = pp.kv_stage(), kept->kv_host = nullptr, kept->card_rows = INT64_MAX;
                }
                const Restore restore{kept, home};
                for (int c = 0; c < chunks; ++c) {
                    const int rows = lens[(size_t) c];
                    const int64_t c0 = at + offs[(size_t) c];
                    const int si = stops.empty() ? -1 : stop_of(c0 + rows);
                    const int r0 = c / rc * rc;   // the chunk's run
                    if (b.moe.layer >= 0 && c == r0) {
                        const int re = std::min(chunks, r0 + rc);
                        pp.experts((int) (bi & 1), c / rc, offs[(size_t) c],
                                   (int) (offs[(size_t) re - 1] + lens[(size_t) re - 1] - offs[(size_t) c]), stream_);
                    }
                    pp.chunk_begin(c, rows, stream_);
                    if (bi == 0) {
                        embed_streams(m_.embedding(), w.io, rows, E, w.streams, stream_);
                        overlay_pictures(w, c0, rows);
                    } else {
                        pp.rows_in(c, rows, stream_);
                    }
                    const Routed routed{pp.pairs() + (size_t) (offs[(size_t) c] - offs[(size_t) r0]) * k * g_.n_latent,
                                        pp.weights((int) (bi & 1)) + (size_t) offs[(size_t) c] * k};
                    block(w, b, rows, keys_of(c0 + rows - 1), false, b.moe.layer >= 0 && rows > kRows ? &routed : nullptr);
                    if (nb) next_inputs(*nb, (int) ((bi + 1) & 1), c, rows);
                    if (si >= 0 && b.b.kind == Kind::Gdp) {   // this layer's state at the stop
                        float* h = snaps_[(size_t) si].host;
                        cudaMemcpyAsync(h + (size_t) b.state * sf, gs_ + (size_t) b.state * sf, sf * 4, cudaMemcpyDeviceToHost,
                                        stream_);
                        cudaMemcpyAsync(h + conv_at + (size_t) b.state * cf, gconv_ + (size_t) b.state * cf, cf * 4,
                                        cudaMemcpyDeviceToHost, stream_);
                    }
                    if (!last) {
                        pp.rows_out(c, rows, stream_);
                        continue;
                    }
                    // the last block: the rows' final states, and the MTP block's caches of the rows before each next token
                    read_norm(w.streams, m_.readout(), m_.output_norm(), g_.rms_eps, rows, E, w.hn, stream_);
                    if (m_.mtp()) {
                        const int32_t* tk = tokens + (c0 - pos0);
                        if (c0 > 0 && mtp_next_ == c0 - 1 && !mtp_history(ds_.w, c0 - 1, 1, tk, h_last_, err)) return false;
                        // (mtp_history stages its tokens into the chunk's io: the chunk's own are not read again)
                        if (rows > 1 && !mtp_history(w, c0, rows - 1, tk + 1, w.hn, err)) return false;
                        cudaMemcpyAsync(h_last_, w.hn + (size_t) (rows - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                        mtp_next_ = c0 + rows - 1;
                        if (si >= 0)
                            cudaMemcpyAsync(snaps_[(size_t) si].host + h_at, h_last_, (size_t) E * 4, cudaMemcpyDeviceToHost,
                                            stream_);
                    }
                    pp.rows_out(c, rows, stream_);   // (keeps the buffers' order for the next group)
                }
                if (kept) kv_copy(home, pp.kv_stage(), at, at + gn, false);
                if (b.moe.layer >= 0) pp.layer_end(stream_);
            }
            a += gn;
            win_pos_ = pos0 + a;
            win_rows_ = 0;
            if (req.progress || a < n) {
                if (cudaStreamSynchronize(stream_) != cudaSuccess || !check(err)) return false;
                if (req.progress) req.progress((int) a);
            }
            if (req.stop && req.stop() && a < n) {
                err = "the read was stopped";
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !check(err)) return false;
    for (size_t k = 0; k < stops.size(); ++k) snaps_[k].at = stops[k];   // the read is through: the copies hold
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt mistral5", "prompt: %d rows layer by layer in %.2f s (%.0f rows/s); %.1f GiB of experts into "
                      "the card (%lld experts from the OS file cache, %.1f GiB of their pages read in first), %.2f s waiting on "
                      "the pack's reads", n, s, n / std::max(s, 1e-9), (double) (pp.bytes_in() - in0) / 1073741824.0,
                      (long long) (pp.cached() - cached0), (double) (pp.missing() - missing0) * 4096 / 1073741824.0,
                      pp.wait_s() - wait0);
    return !m_.experts()->failed(err);
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens < 1) return {};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    // (a read in parts: backed for the whole of it at once)
    if (model::Result f = fit(r.pos + std::max(r.n_tokens, r.total_tokens), true); !f.ok()) return f;
    std::string err;
    if (layer_read(r.n_tokens) && !prompt_->back_rows(r.n_tokens, stops_.size(), err))
        return {model::Status::Refused, "mistral5: " + err};
    stale_ = true;   // until the read is in
    for (Snap& s : snaps_) s.at = -1;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    int t0 = 0;
    if (prompt_ && r.n_tokens >= kLayersFrom) {
        if (!read_layers(r.tokens, r.n_tokens, r.pos, r, err)) return {model::Status::Error, "mistral5: " + err};
        t0 = r.n_tokens;
    }
    int64_t reported = t0;
    for (; t0 < r.n_tokens;) {
        const int n = std::min(kRows, r.n_tokens - t0);
        if (!settle(r.pos + t0, err) || !forward(r.tokens + t0, n, r.pos + t0, 0, err))
            return {model::Status::Error, "mistral5: " + err};
        t0 += n;
        if (r.progress && t0 - reported >= 8 * kRows) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the read failed"};
            r.progress(t0);
            reported = t0;
        }
        if (r.stop && r.stop()) {
            cudaStreamSynchronize(stream_);
            return {model::Status::Error, "mistral5: the read was stopped"};
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the read failed"};
    if (r.progress) r.progress(r.n_tokens);
    stops_.clear();
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
