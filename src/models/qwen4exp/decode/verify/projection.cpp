#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/core/w16.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <set>
#include <string>
#include <tuple>

namespace basalt::core::verify_detail {

// one stderr line per distinct fast-path fallback (what, a, b)
void note_fallback(const char* what, int a, int b) {
    static std::mutex mu;
    static std::set<std::tuple<std::string, int, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({what, a, b}).second)
        basalt::log::warn("basalt verify", "fallback: %s (types %d / %d)", what, a, b);
}
// a dense projection of the window: dense_tc where dense_tc_mask has the projection's bit and the type, else
// native_mmvq (either one for every window width, so a column's value never depends on T)
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s) {
    if ((kernels::dense_tc_mask() & bit) && kernels::dense_tc_supported(type, n_in, n_out, w) &&
        kernels::dense_tc_type_on(type))
        kernels::dense_tc(type, w, xq, y, n_in, n_out, n, s);
    else {
        if (kernels::dense_tc_mask() & bit) note_fallback("dense_tc projection on native_mmvq", bit, type);
        kernels::native_mmvq(type, w, xq, y, n_in, n_out, n, s);
    }
}

bool bf16_rows_raw(const uint16_t* w, basalt::kernels::W16 fmt, const float* x, int64_t ldx, float* y, int64_t ldy,
                   int64_t n_in, int64_t n_out, int n, void* s, std::string& err) {
    if (w == nullptr || x == nullptr || y == nullptr || n < 1 || n_in <= 0 || n_out <= 0) {
        err = "verify: a 16-bit projection without its weight, rows or outputs";
        return false;
    }
    for (int t0 = 0; t0 < n; t0 += 8) {
        const int nt = std::min(8, n - t0);
        basalt::kernels::bf16_gemv_fp32_mmvf_multi(x + (size_t) t0 * ldx, ldx, w, fmt, y + (size_t) t0 * ldy, ldy, n_in,
                                                   n_out, nt, s);
    }
    return true;
}

bool bf16_rows(const WeightRef* w, const float* x, int64_t ldx, float* y, int64_t ldy, int64_t n_in, int64_t n_out,
               int n, void* s, std::string& err) {
    if (w == nullptr || !is_w16(*w) || w->ne0 != n_in || w->ne1 != n_out) {
        err = "verify: a projection is not the BF16 or F16 tensor of this shape";
        return false;
    }
    return bf16_rows_raw((const uint16_t*) w->data, w16_format(*w), x, ldx, y, ldy, n_in, n_out, n, s, err);
}

// Memory bandwidth of a card from its attributes, bytes per second.
double card_bandwidth(int dev) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return 2.0 * khz * 1e3 * bits / 8.0;
}

}  // namespace basalt::core::verify_detail
