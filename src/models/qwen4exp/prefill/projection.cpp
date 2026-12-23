#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/f16_bf16.hpp"
#include "basalt/core/w16.hpp"
#include "basalt/log.hpp"
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
// An F16 layer (lo16 F16, the matrix's copy dequantized to F16) takes the product and gr_mix_r: the one kernel reads BF16.
void up_mix(Gemm& gm, const uint16_t* w_up, basalt::kernels::W16 fmt, const uint16_t* lo16, float* gated, const float* R,
            const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
            void* stream) {
    const bool bf = fmt == basalt::kernels::W16::Bf16;
    const uint16_t* w = bf && T >= kUpMixMinT ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.w16_w(lo16, w_up, fmt, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (the model pack must carry them)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}
bool w16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* x_h, const uint16_t* x_bf, float* Y, int64_t T,
              const std::string& name, std::string& err, int64_t ldy) {
    if (w->native_data) return native_proj(gm, w, x_h, Y, T, name, err, ldy);   // an EXL3 checkpoint's indexer
    if (!core::is_w16(*w) || !w->data) { err = "prefill: " + name + " is not a resident BF16 or F16 tensor"; return false; }
    const basalt::kernels::W16 fmt = core::w16_format(*w);
    gm.w16_w(fmt == basalt::kernels::W16::F16 ? x_h : x_bf, (const uint16_t*) w->data, fmt, Y, T, w->ne1 > 0 ? w->ne1 : 1,
             w->ne0, ldy);
    return true;
}
bool dense_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* x16, const uint16_t* xbf, float* Y, int64_t T,
                const std::string& name, std::string& err) {
    return w->native_data ? native_proj(gm, w, x16, Y, T, name, err) : bf16_proj(gm, w, xbf, Y, T, name, err);
}
bool dense_proj_h(Gemm& gm, const core::WeightRef* w, uint16_t* x16, int64_t n_in, float* Y, int64_t T,
                  const std::string& name, std::string& err, void* stream) {
    if (w->native_data) return native_proj(gm, w, x16, Y, T, name, err);
    basalt::kernels::f16_to_bf16_inplace(x16, T * n_in, stream);
    return bf16_proj(gm, w, x16, Y, T, name, err);
}

}

}  // namespace basalt::prefill
