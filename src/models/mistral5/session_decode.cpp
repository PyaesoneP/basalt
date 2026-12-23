// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows and the sampling calls on a window's rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    for (Snap& s : snaps_) s.at = -1;   // the read's stops are behind: their checkpoints were taken
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    std::string err;
    if (!fit(r.pos, false, err)) return {model::Status::Refused, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "mistral5: " + err};
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0 + n - head, head, err);
        if (!p || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            cudaMemcpy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) !=
                cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (bias_on_ &&
        cudaMemcpyAsync(d_bias_, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the logit bias upload failed"};
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    bk::SamplerParams sp = sampling_;
    if (bias && cudaMemcpyAsync(d_redraw_bias_, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the logit bias upload failed"};
    sp.logit_bias = bias ? d_redraw_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.counter += (uint64_t) row;
    bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab,
                      history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, sp, pick_ + 24, stream_);
    if (cudaMemcpyAsync(pick_h_ + 24, pick_ + 24, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the masked draw failed"};
    token = pick_h_[24];
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (cudaMemcpyAsync(pick_ + 32, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the picks' upload failed"};
    bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, pick_ + 32, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

}  // namespace basalt::models::mistral5
