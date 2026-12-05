#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4moe/decode/verify.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/pdl.hpp"

namespace basalt::core {
using namespace verify_detail;

// The GDN mixer of a window: the qkv and gate projections of the attention half's mixed rows, conv and gates, the
// recurrence with its gated norm, and the out projection. Every projection is the pack's BF16 tensor on fp32 rows.
bool Verifier::WindowRecorder::gdn(int64_t l, const LayerView& v) {
    using namespace basalt::kernels;
    const int n = T;
    float* xm = v_.mixed_;
    // ======================= GDN =======================
    const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                    *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                    *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                    *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                    *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    const int64_t gi = gdn_idx[(size_t) l];
    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* qkv = v_.qkv_L_ + (size_t) gi * MT * C;
    float* hb = v_.h_L_ + (size_t) gi * MT * C;
    float* gate = v_.gate_L_ + (size_t) gi * MT * HV;
    float* beta = v_.beta_L_ + (size_t) gi * MT * HV;
    PdlScope ps(pdl);   // the layer's GDN kernels, after the hc read
    if (!bf16_rows(wqkv, xm, N, qkv, C, N, C, n, cs, err)) return false;
    stamp(l, 2);
    // the conv over the window (each row from its segment's history in a batch window), then the gates
    if (v_.batch_rec_) {
        gdn_conv_l2_seg(v_.segb_, (size_t) gi * gdn_floats + (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                        qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs);
    } else
        gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, 0);
    stamp(l, 3);
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate, beta, (int) N, (int) HV, n, cs);
    stamp(l, 4);
    if (!bf16_rows(wg, xm, N, v_.z_, ZV, N, ZV, n, cs, err)) return false;
    stamp(l, 5);
    // the recurrence from the untouched state over tokens [0, T), then the closing norm into y (fp32)
    if (v_.batch_rec_) {
        gdn_step_norm_seg(v_.segb_, (size_t) gi * gdn_floats, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data,
                          EPS, v_.y_, (int) HK, (int) HV, n, cs);
    } else
        gdn_step_norm_multi(state, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data, EPS, v_.y_, (int) HK,
                            (int) HV, T, nullptr, cs, 0);
    stamp(l, 6);
    if (!bf16_rows(wout, v_.y_, ZV, v_.bo_, N, ZV, N, n, cs, err)) return false;
    return true;
}

}  // namespace basalt::core
