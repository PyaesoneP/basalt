// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt reads: windows of kRows rows through the decode
// forward, so a prompt's rows come out exactly as decoded ones would.
#include "models/mistral5/session_internal.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens < 1) return {};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    std::string err;
    stale_ = true;   // until the read is in
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        if (!settle(r.pos + t0, err) || !forward(r.tokens + t0, n, r.pos + t0, 0, err))
            return {model::Status::Error, "mistral5: " + err};
        if (r.progress && (t0 / kRows) % 8 == 7) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the read failed"};
            r.progress(t0 + n);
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
