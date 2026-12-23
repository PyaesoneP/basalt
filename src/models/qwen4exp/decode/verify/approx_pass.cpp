// The read-ahead's approximate pass: layer l + 2's router logits while layer l waits for its experts.
//
// Once layer l has routed, its experts are read and computed by the CPU while the GPU waits.  This pass runs layers
// l + 1 and l + 2 again in that time from what layer l's FFN read left (the hyper-connection streams, its inject
// row and its FFN input), on scratch rows and a low-priority stream of its own:
//
//   - each FFN is its shared expert alone (the routed experts are what is being waited for);
//   - each GDN layer's recurrence runs from the committed state, which a window never writes (gdn_window.hpp);
//   - no kernel of the pass waits on anything outside its own launch and none needs its blocks resident together, so
//     it always ends, and the window's kernels that need every SM (the mid chain) get them back;
//   - each QSA layer's attention runs without its appends, which write the cache (only the window may): the query
//     over the cells the cache holds, the window's own among them as an earlier window left them.  The selection is
//     the one-CTA kernel, not the cluster one, which waits for SMs the window may hold.  A cache that streams its
//     pages or stores them rotated leaves the attention out;
//   - the hyper-connection reads and the router are the window's own kernels, on a counter set of their own
//     (HcFusedArgs::side).
//
// It reads the window's buffers and states and writes none of them, so what is computed is unchanged.  The inputs are
// copied when the pass starts; a window that has moved past layer l by then gives a worse guess, not a wrong answer.

#include "common.hpp"
#include "basalt/core/w16.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/read_ahead.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/log.hpp"
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

struct Verifier::Approx {
    std::mutex mu;            // one pass at a time, and the window's close waits for the pass in flight
    bool open = false;        // a window is in flight
    bool failed = false;      // a pass failed once: no more
    cudaStream_t s = nullptr;
    void* arena = nullptr;
    float *R = nullptr, *xn = nullptr, *mixed = nullptr, *bo = nullptr, *inj = nullptr, *inj2 = nullptr;
    float *lo = nullptr, *rs = nullptr, *qkv = nullptr, *h = nullptr, *z = nullptr, *o = nullptr, *gate = nullptr, *beta = nullptr;
    float *logits = nullptr, *w = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_g = nullptr;
    int32_t* ids = nullptr;
    uint8_t *xq = nullptr, *sxq = nullptr;
    float* h_logits = nullptr;   // pinned
    std::vector<int64_t> gdn_idx;
    bool q8_rows = false;        // the fused read writes mixed's q8_1 rows
    bool attn = false;           // each QSA layer's attention runs, without its appends
    float *qfull = nullptr, *qcur = nullptr, *qidx = nullptr, *scores = nullptr, *attn_o = nullptr, *attn32 = nullptr,
          *attn_scr = nullptr;
    int32_t* sel = nullptr;
    std::vector<int64_t> qsa_idx;
};

bool Verifier::approx_open(std::string& err) {
    if (ap_ != nullptr) return true;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    if (next_ != nullptr || lb_ != 0 || (le_ >= 0 && le_ != g.n_layers)) {
        err = "the approximate pass needs every layer on one card";
        return false;
    }
    if (!basalt::kernels::hc_fused_supported() || !basalt::models::qwen4exp::shape_is_flash()) {
        err = "the approximate pass needs the fused hyper-connection read (Flash-Next on Blackwell)";
        return false;
    }
    if (g.n_expert != 512 || ss.k != 10) {
        err = "the approximate pass needs the 512-expert, top-10 router";
        return false;
    }
    if (!basalt::kernels::dec_gdn_rec_supported((int) g.n_embd)) {
        err = "the approximate pass needs dec_gdn_rec at this width";
        return false;
    }
    // every GDN layer's projections native (dense_proj); the shared experts native or BF16
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const LayerView v(*wt_, l);
        if (is_qsa_layer(g, l)) continue;
        for (const char* nm : {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"}) {
            const WeightRef* r = v.get(nm);
            if (r == nullptr || r->native_data == nullptr) {
                err = "the approximate pass needs native GDN projections (" + v.name(nm) + ")";
                return false;
            }
        }
    }
    const OnDevice on_device(device_);
    auto* a = new Approx();
    {   // the attention without appends: a resident INT8 or FP16 cache, unrotated, native projections
        const basalt::kernels::QsaShapes s = shapes_of(g);
        std::string why;
        if (!basalt::kernels::qsa_dec_fused_supported(s)) why = "the fused query post does not take this shape";
        for (int64_t i = 0; i < ss.qsa_alloc; ++i)
            if (const QsaState& st = ss.qsa_states[i];
                why.empty() && (st.kv_mode != 0 || st.kv_rot || st.kv_hybrid || st.kv_q4))
                why = "it needs every page in VRAM and an unrotated cache";
        for (int64_t l = 0; why.empty() && l < g.n_layers; ++l) {
            if (!is_qsa_layer(g, l)) continue;
            const LayerView v(*wt_, l);
            for (const char* nm : {"attn_q.weight", "attn_output.weight"}) {
                const WeightRef* r = v.get(nm);
                if (r == nullptr || r->native_data == nullptr) why = "it needs native attention projections";
            }
        }
        a->attn = why.empty();
        if (!a->attn) basalt::log::info("basalt verify", "read-ahead: the approximate pass leaves attention out: %s", why.c_str());
    }
    const int64_t T = max_t_, N = g.n_embd, HC = g.hc, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, NE = g.n_expert, K = ss.k;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), g.n_head * g.head_dim);
    auto carve = [&](Bump& b) {
        a->R = b.take<float>(T * HC * N); a->xn = b.take<float>(T * HC * N);
        a->mixed = b.take<float>(T * N); a->bo = b.take<float>(T * N);
        a->inj = b.take<float>(T * HC); a->inj2 = b.take<float>(T * HC);
        a->lo = b.take<float>(T * (uint64_t) g.hc_lr); a->rs = b.take<float>(T * HC);
        a->qkv = b.take<float>(T * C); a->h = b.take<float>(T * C); a->z = b.take<float>(T * ZV); a->o = b.take<float>(T * ZV);
        a->gate = b.take<float>(T * HV); a->beta = b.take<float>(T * HV);
        a->logits = b.take<float>(T * NE); a->w = b.take<float>(T * K); a->ids = b.take<int32_t>(T * K);
        a->sh_gate = b.take<float>(T * (uint64_t) g.n_ff); a->sh_up = b.take<float>(T * (uint64_t) g.n_ff);
        a->sh_g = b.take<float>(T + 4);
        a->xq = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
        a->sxq = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
        if (a->attn) {
            const int64_t NH = g.n_head, HD = g.head_dim;
            a->qfull = b.take<float>(T * NH * 2 * HD); a->qcur = b.take<float>(T * NH * HD);
            a->qidx = b.take<float>(T * g.idx_q_heads * g.idx_key_dim);
            a->scores = b.take<float>(T * (uint64_t) max_blocks_); a->sel = b.take<int32_t>(T * (uint64_t) cap_);
            a->attn_o = b.take<float>(T * NH * HD); a->attn32 = b.take<float>(T * NH * HD);
            a->attn_scr = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        }
    };
    Bump count;
    carve(count);
    int least = 0, greatest = 0;   // the lowest priority: the window's kernels go first
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaMalloc(&a->arena, count.used) != cudaSuccess ||
        cudaHostAlloc((void**) &a->h_logits, (size_t) T * NE * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaStreamCreateWithPriority(&a->s, cudaStreamNonBlocking, least) != cudaSuccess) {
        cudaGetLastError();
        ap_ = a;
        approx_close();
        err = "the approximate pass's buffers (" + std::to_string(count.used >> 20) + " MiB of VRAM) do not fit";
        return false;
    }
    cudaMemset(a->arena, 0, count.used);
    Bump real;
    real.base = (uint8_t*) a->arena;
    carve(real);
    a->gdn_idx.assign((size_t) g.n_layers, -1);
    for (int64_t l = 0, gi = 0; l < g.n_layers; ++l)
        if (!is_qsa_layer(g, l)) a->gdn_idx[(size_t) l] = gi++;
    a->qsa_idx.assign((size_t) g.n_layers, -1);
    for (int64_t l = 0, qi = 0; l < g.n_layers; ++l)
        if (is_qsa_layer(g, l)) a->qsa_idx[(size_t) l] = qi++;
    a->q8_rows = basalt::kernels::hc_fused_q8_rows_ok();
    ap_ = a;
    basalt::log::info("basalt verify", "read-ahead: the approximate pass (%.1f MiB of VRAM)%s", count.used / 1048576.0,
                      a->attn ? ", with attention" : "");
    return true;
}

void Verifier::approx_close() {
    if (ap_ == nullptr) return;
    const OnDevice on_device(device_);
    if (ap_->s) {
        cudaStreamSynchronize(ap_->s);
        cudaStreamDestroy(ap_->s);
    }
    if (ap_->arena) cudaFree(ap_->arena);
    if (ap_->h_logits) cudaFreeHost(ap_->h_logits);
    delete ap_;
    ap_ = nullptr;
}

void Verifier::approx_window(bool open) {
    if (ap_ == nullptr) return;
    std::lock_guard<std::mutex> lk(ap_->mu);   // closing: the pass in flight has ended
    ap_->open = open && !ap_->failed;
}

bool Verifier::approx_logits(int64_t l, int n_tok, float* out) {
    using namespace basalt::kernels;
    Approx* a = ap_;
    if (a == nullptr) return false;
    const ModelGeometry& g = *g_;
    const int64_t t = l + kReadAheadLead;
    if (l < 0 || t >= g.n_layers || n_tok < 1 || n_tok > max_t_) return false;
    std::lock_guard<std::mutex> lk(a->mu);
    if (!a->open) return false;
    const OnDevice on_device(device_);
    const WeightTable& wt = *wt_;
    const SessionState& ss = *ss_;
    const int n = n_tok;
    const int64_t N = g.n_embd, HC = g.hc, C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HK = g.ssm_k_heads;
    const int64_t HV = g.ssm_v_heads, NE = g.n_expert;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    cudaStream_t s = a->s;
    std::string err;
    // layer l's state after its FFN read: the streams, the FFN's inject row and its input
    cudaMemcpyAsync(a->R, R_, (size_t) n * HC * N * 4, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(a->inj2, inj2_, (size_t) n * HC * 4, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(a->mixed, mixed_, (size_t) n * N * 4, cudaMemcpyDeviceToDevice, s);
    // a layer's FFN as its shared expert alone, into bo
    auto shared = [&](int64_t j) {
        const LayerView v(wt, j);
        const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                        *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
        if (!wgi || !wsg || !wsu || !wsd) return false;
        if (wsg->native_data == nullptr)
            return shared_window(n, a->mixed, wsg, wsu, wsd, wgi, a->sh_gate, a->sh_up, a->sh_g, a->bo, N, g.n_ff, s, err);
        NativeSharedWeights nsw;
        nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
        nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
        nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
        nsw.q8_1 = a->sxq;
        shared_expert_multi(n, a->mixed, nsw, (const uint16_t*) wgi->data, w16_format(*wgi), a->sh_gate, a->sh_up, a->sh_g, a->bo, N,
                            g.n_ff, s);
        return true;
    };
    // one hyper-connection read: half 0 before the mixer (folds the FFN's write), 1 before the FFN (folds the
    // mixer's, and routes when `router`)
    auto read = [&](int64_t j, int half, const WeightRef* router) {
        const LayerView v(wt, j);
        const char* pfx = half == 0 ? "hc_attn_" : "hc_ffn_";
        const WeightRef* wn = need(v, (std::string(pfx) + "norm.weight").c_str(), err);
        const WeightRef* wd = need(v, (std::string(pfx) + "down.weight").c_str(), err);
        const WeightRef* wu = need(v, (std::string(pfx) + "up.weight").c_str(), err);
        const WeightRef* wi = need(v, (std::string(pfx) + "inject.weight").c_str(), err);
        if (!wn || !wd || !wu || !wi) return false;
        HcFusedArgs h;
        h.T = n; h.R = a->R; h.R_out = a->R; h.apply = true;
        h.bo_prev = a->bo; h.inj_prev = half == 0 ? a->inj2 : a->inj;
        h.w_norm = (const float*) wn->data; h.w_down = (const uint16_t*) wd->data;
        h.w_up = (const uint16_t*) wu->data; h.w_inject = (const uint16_t*) wi->data;
        h.eps = EPS; h.lo = a->lo; h.rs = a->rs; h.inject_out = half == 0 ? a->inj : a->inj2;
        h.mixed = a->mixed; h.xn = a->xn;
        if (router != nullptr) {
            h.w_router = (const uint16_t*) router->data;
            h.router_f16 = router->kind == WeightKind::F16InF32;
            h.logits = a->logits; h.ids = a->ids; h.weights = a->w;
        }
        if (a->q8_rows) h.xq = a->xq;
        h.side = true;
        hc_fused_read(h, s);
        if (!a->q8_rows) native_quantize_q8_1(a->mixed, a->xq, (int) N, n, s);
        return true;
    };
    // the GDN mixer from the committed state, into bo
    auto gdn = [&](int64_t j) {
        const LayerView v(wt, j);
        const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                        *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                        *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                        *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                        *wsa = need(v, "ssm_a", err);
        if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
        if (kernels::dense_tc_pair_supported(wqkv->native_type, wg->native_type, (int) N) &&
            ((uintptr_t) wqkv->native_data & 15) == 0 && ((uintptr_t) wg->native_data & 15) == 0) {
            kernels::dense_tc_pair(wqkv->native_type, wqkv->native_data, a->qkv, (int) C, wg->native_type,
                                   wg->native_data, a->z, (int) ZV, a->xq, (int) N, n, s);
        } else {
            dense_proj(1, wqkv->native_type, wqkv->native_data, a->xq, a->qkv, (int) N, (int) C, n, s);
            dense_proj(2, wg->native_type, wg->native_data, a->xq, a->z, (int) N, (int) ZV, n, s);
        }
        DecRecArgs ra;
        ra.state = ss.gdn_state + (size_t) (a->gdn_idx[(size_t) j] - ss.gdn_ord0) * gdn_floats;
        ra.qkv = a->qkv; ra.conv_w = (const float*) wc->data; ra.x = a->mixed;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data; ra.ab_f16 = wa->kind == WeightKind::F16InF32;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = a->z;
        ra.gamma = (const float*) wnm->data; ra.h = a->h; ra.gate = a->gate; ra.beta = a->beta; ra.yq = a->xq;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
        ra.early_trigger = false;
        // the recurrence without thread-block clusters (the same bits as dec_gdn_rec): a cluster launch waits for four
        // free SMs together, which the window's mid chain, holding every SM it has while it waits for the rest, may
        // never leave it
        ra.o = a->o;
        dec_gdn_rec_split(ra, n, s);
        dec_gdn_rec_norm(ra, n, s);
        dense_proj(4, wout->native_type, wout->native_data, a->xq, a->bo, (int) ZV, (int) N, n, s);
        return true;
    };
    // a QSA layer's attention without its appends, into bo
    auto qsa = [&](int64_t j) {
        const LayerView v(wt, j);
        const WeightRef *wq = need(v, "attn_q.weight", err), *wo = need(v, "attn_output.weight", err),
                        *wiq = need(v, "indexer.q_proj.weight", err), *wqn = need(v, "attn_q_norm.weight", err),
                        *wiqn = need(v, "indexer.q_norm.weight", err);
        if (!wq || !wo || !wiq || !wqn || !wiqn) return false;
        const QsaState& st = ss.qsa_states[(size_t) (a->qsa_idx[(size_t) j] - ss.qsa_ord0)];
        const basalt::kernels::QsaShapes qs = shapes_of(g);
        const int64_t NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv, IQ = g.idx_q_heads, ID = g.idx_key_dim;
        dense_proj(8, wq->native_type, wq->native_data, a->xq, a->qfull, (int) N, (int) (NH * 2 * HD), n, s);
        if (wiq->native_data != nullptr)   // an EXL3 checkpoint's indexer, on the q8_1 rows the query read
            dense_proj(0, wiq->native_type, wiq->native_data, a->xq, a->qidx, (int) N, (int) (IQ * ID), n, s);
        else
            bf16_gemv_fp32_mmvf_multi(a->mixed, N, (const uint16_t*) wiq->data, w16_format(*wiq), a->qidx, IQ * ID, N, IQ * ID,
                                      n, s);
        QsaDecQPost qp;
        qp.q_full = a->qfull; qp.qcur = a->qcur; qp.pos_q = pos_;
        qp.q_norm = (const float*) wqn->data; qp.q_idx = a->qidx; qp.pos_i = pos_ + (size_t) max_t_ * (NH + NKV);
        qp.idx_q_norm = (const float*) wiqn->data; qp.eps = EPS;
        qsa_dec_q_post(qp, n, qs, basalt::kernels::rope_scaling(), s);
        qsa_block_scores(st.idx_pooled, st.idx_dead, a->qidx, step_, n, max_blocks_, qs, a->scores, s, -1, true);
        qsa_block_topk_ref(a->scores, step_, n, max_blocks_, cap_, qs, a->sel, s);
        const QsaAttnPools pools = qsa_attn_pools(st);
        if (qsa_dec_attn_supported(pools, qs)) {   // the chunks, and the merge applies the gate
            qsa_dec_attn(a->qcur, pools, a->sel, step_, cap_, qs, a->attn_scr, a->attn_o, n, s, a->qfull, a->attn32,
                         nullptr, nullptr);
        } else {
            qsa_decode_attn_batch(a->qcur, pools, a->sel, step_, cap_, qs, a->attn_scr, a->attn_o, n, s);
            native_qsa_gate_apply(a->attn_o, a->qfull, a->attn32, (int) (n * NH), (int) HD, s);
        }
        native_quantize_q8_1(a->attn32, a->xq, (int) (NH * HD), n, s);
        dense_proj(16, wo->native_type, wo->native_data, a->xq, a->bo, (int) (NH * HD), (int) N, n, s);
        return true;
    };
    bool ok = shared(l);
    for (int64_t j = l + 1; ok && j <= t; ++j) {
        ok = read(j, 0, nullptr);
        if (!ok) break;
        if (is_qsa_layer(g, j)) {
            if (a->attn) ok = qsa(j);
            else cudaMemsetAsync(a->bo, 0, (size_t) n * N * 4, s);
        } else {
            ok = gdn(j);
        }
        if (!ok) break;
        const WeightRef* router = LayerView(wt, j).get("ffn_gate_inp.weight");
        if (router == nullptr) { err = "no router"; ok = false; break; }
        ok = read(j, 1, j == t ? router : nullptr);
        if (ok && j < t) ok = shared(j);
    }
    if (ok) cudaMemcpyAsync(a->h_logits, a->logits, (size_t) n * NE * 4, cudaMemcpyDeviceToHost, s);
    const cudaError_t e = cudaStreamSynchronize(s);
    if (!ok || e != cudaSuccess) {
        static std::once_flag warned;
        std::call_once(warned, [&] {
            basalt::log::warn("basalt verify", "the approximate pass failed (%s): no read-ahead from it",
                              ok ? cudaGetErrorString(e) : err.c_str());
        });
        a->failed = true;
        a->open = false;
        return false;
    }
    std::memcpy(out, a->h_logits, (size_t) n * NE * sizeof(float));
    return true;
}

}  // namespace basalt::core
