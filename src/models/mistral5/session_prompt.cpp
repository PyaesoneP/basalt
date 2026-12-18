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
}  // namespace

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
    try {
        for (int64_t a = 0; a < n;) {
            const int64_t gn = std::min<int64_t>(pp.group(), n - a);
            const int chunks = (int) ((gn + R - 1) / R);
            const int64_t at = pos0 + a;
            pp.group_begin(tokens + a, gn, at, stream_);
            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                const BlockWeights& b = blocks[bi];
                const bool last = bi + 1 == blocks.size();
                if (b.moe.layer >= 0) {
                    // the stager then reads the next MoE layer: this group's, or the next group's first
                    int next = moe_after[bi + 1];
                    if (next < 0 && a + gn < n) next = moe_after[0];
                    if (!pp.layer_begin(b.moe.layer, next, err)) return false;
                }
                for (int c = 0; c < chunks; ++c) {
                    const int rows = (int) std::min<int64_t>(R, gn - (int64_t) c * R);
                    const int64_t c0 = at + (int64_t) c * R;
                    pp.chunk_begin(c, rows, stream_);
                    if (bi == 0) {
                        embed_streams(m_.embedding(), w.io, rows, E, w.streams, stream_);
                        overlay_pictures(w, c0, rows);
                    } else {
                        pp.rows_in(c, rows, stream_);
                    }
                    block(w, b, rows, keys_of(c0 + rows - 1), false);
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
                    }
                    pp.rows_out(c, rows, stream_);   // (keeps the buffers' order for the next group)
                }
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
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt mistral5", "prompt: %d rows layer by layer in %.2f s (%.0f rows/s); %.1f GiB of experts into "
                      "the card, %.2f s waiting on the pack's reads", n, s, n / std::max(s, 1e-9),
                      (double) (pp.bytes_in() - in0) / 1073741824.0, pp.wait_s() - wait0);
    return !m_.experts()->failed(err);
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens < 1) return {};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    std::string err;
    stale_ = true;   // until the read is in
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
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
