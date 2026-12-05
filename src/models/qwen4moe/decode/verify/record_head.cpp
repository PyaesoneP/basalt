#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4moe/decode/verify.hpp"
#include "basalt/models/qwen4moe/decode/native_head.hpp"
#include "basalt/models/qwen4moe/kernels/fused_gr.hpp"
#include "basalt/kernels/sampler.hpp"
#include <algorithm>
#include <exception>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// The head of a window: the output hyper-connection mix of each column, then the logits through the pack's BF16
// output.weight (the whole vocabulary in one pass over the weight, fp32 rows), then the greedy argmax of each column.
bool Verifier::WindowRecorder::head() {
    using namespace basalt::kernels;
    stamp(g.n_layers, 0);
    const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                    *hu = wt.find("output_hc_up.weight");
    if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
    if (v_.head_ == nullptr || !v_.head_->loaded() || v_.head_->type() != 30) {
        err = "verify: the head is not the pack's BF16 output.weight";
        return false;
    }
    if (fuse_head_gr) {
        FusedGrArgs fa[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& a = fa[t];
            a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
            a.bo_prev = v_.bo_ + t * N; a.inj_prev = v_.inj2_ + t * HC;
            a.w_norm = (const float*) hn->data;
            a.w_down = (const uint16_t*) hd->data;
            a.w_up = (const uint16_t*) hu->data;
            a.w_inject = nullptr;
            a.eps = EPS;
            a.lo = v_.lo_ + t * g.hc_lr;
            a.rs = v_.rs_ + t * HC;
            a.inject_out = v_.head_inj_;
            a.mixed = v_.head_mixed_ + t * N;
        }
        fused_gr_read_multi(fa, T, v_.xn_, cs);
    } else {
        for (int t = 0; t < T; ++t) {
            BlockBuffers bb = ss.block;
            bb.R = Rt(t);
            bb.mixed = v_.head_mixed_ + t * N;
            if (!lm_head_mix(wt, g, bb, cs, err)) return false;
        }
    }
    try {
        // logits[t, v] = output.weight[v] . head_mixed[t]
        if (!bf16_rows_raw((const uint16_t*) v_.head_->weights(), v_.head_mixed_, N, v_.head_logits_, v_.n_vocab_, N,
                           (int64_t) v_.n_vocab_, T, cs, err))
            return false;
    } catch (const std::exception& e) {
        err = std::string("verify head: ") + e.what();
        return false;
    }
    // Greedy is recorded here (no extra launch or sync per window). A request that samples or penalizes is sampled
    // again host-side after the replay (run()) with its own parameters and a fresh draw counter.
    SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sample_tokens(v_.head_logits_, T, (int) v_.n_vocab_, nullptr, 0, sp, v_.m_out_, cs);
    stamp(g.n_layers, 1);
    return true;
}

}  // namespace basalt::core
