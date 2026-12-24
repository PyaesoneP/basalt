// src/kernels/cpu/exl3_expert.cpp - EXL3 routed experts in the CPU pool (include/basalt/kernels/cpu/exl3_expert.hpp).
#include "basalt/kernels/cpu/exl3_expert.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

#if defined(BASALT_EXL3)
#include "basalt/kernels/vendor/exl3/exl3_cpu.hpp"
#endif

namespace basalt::kernels::cpu {

#if defined(BASALT_EXL3)
namespace x3c = basalt::kernels::exl3k::cpu;
namespace {
constexpr int kChunk = x3c::kExl3CpuMaxN;   // activations decoded together
int code_of(int t) { const int k2 = t - 160; return k2 % 2 == 0 ? k2 / 2 : 10 + k2 / 2; }
x3c::Exl3Part part(const NativeFmt& f, const uint8_t* blob, int r, int k, int n) {
    x3c::Exl3Part p;
    p.trellis = (const uint32_t*) (blob + f.x3_tr[r]);
    p.suh = (const uint16_t*) (blob + f.x3_suh[r]);
    p.svh = (const uint16_t*) (blob + f.x3_svh[r]);
    p.k = k, p.n = n, p.K = code_of(f.gu_type);
    return p;
}
// y[t][r] = (x_t W)[r] for the bands covering [r0, r1), written only inside [r0, r1); `post` (gate/up) or a plain copy
void rows(const x3c::Exl3Part& m, const float* const* x, int nt, int r0, int r1, float* const* y) {
    thread_local std::vector<float> xh, acc, band;
    xh.resize((size_t) kChunk * m.k);
    acc.resize((size_t) kChunk * 128);
    band.resize(128);
    for (int t0 = 0; t0 < nt; t0 += kChunk) {
        const int c = std::min(kChunk, nt - t0);
        float xs[kChunk];
        const float* xp[kChunk];
        float* ap[kChunk];
        for (int i = 0; i < c; ++i) {
            xs[i] = x3c::exl3_cpu_prepare(m, x[t0 + i], xh.data() + (size_t) i * m.k);
            xp[i] = xh.data() + (size_t) i * m.k;
            ap[i] = acc.data() + (size_t) i * 128;
        }
        for (int c0 = r0 / 128 * 128; c0 < r1; c0 += 128) {
            x3c::exl3_cpu_band_acc_n(m, xp, c, c0, 0, m.k / 16, ap);
            const int a = std::max(r0, c0), e = std::min(r1, c0 + 128);
            for (int i = 0; i < c; ++i) {
                x3c::exl3_cpu_band_out(m, ap[i], xs[i], c0, band.data());
                for (int r = a; r < e; ++r) y[t0 + i][r] = band[(size_t) (r - c0)];
            }
        }
    }
}
}  // namespace

bool exl3_cpu_available() noexcept { return true; }

void exl3_half_rows(const NativeFmt& f, const uint8_t* blob, bool up, const void* const* act, int nt, float* const* y,
                    int r0, int r1) {
    std::vector<const float*> xp((size_t) nt);
    for (int t = 0; t < nt; ++t) xp[(size_t) t] = (const float*) act[t];
    rows(part(f, blob, up ? 1 : 0, (int) f.n_embd, (int) f.n_ff), xp.data(), nt, r0, r1, y);
}

void exl3_glu(int nt, float* const* ff, const float* const* up, int r0, int r1) {
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) {
            const float g = ff[t][r], u = up[t][r];
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
}

void exl3_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                  int r1) {
    thread_local std::vector<float> ubuf;
    ubuf.resize((size_t) nt * (size_t) f.n_ff);
    std::vector<float*> up((size_t) nt);
    for (int t = 0; t < nt; ++t) up[(size_t) t] = ubuf.data() + (size_t) t * (size_t) f.n_ff;
    exl3_half_rows(f, blob, false, act, nt, ff, r0, r1);
    exl3_half_rows(f, blob, true, act, nt, up.data(), r0, r1);
    exl3_glu(nt, ff, up.data(), r0, r1);
}

void exl3_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                    int r1) {
    std::vector<const float*> xp((size_t) nt);
    for (int t = 0; t < nt; ++t) xp[(size_t) t] = (const float*) hq[t];
    rows(part(f, blob, 2, (int) f.n_ff, (int) f.n_embd), xp.data(), nt, r0, r1, out);
}
#else
bool exl3_cpu_available() noexcept { return false; }
void exl3_gu_rows(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) {
    basalt::log::error("basalt", "EXL3 experts: this engine was built without BASALT_EXL3");
    std::abort();
}
void exl3_half_rows(const NativeFmt&, const uint8_t*, bool, const void* const*, int, float* const*, int, int) {
    basalt::log::error("basalt", "EXL3 experts: this engine was built without BASALT_EXL3");
    std::abort();
}
void exl3_glu(int, float* const*, const float* const*, int, int) {
    basalt::log::error("basalt", "EXL3 experts: this engine was built without BASALT_EXL3");
    std::abort();
}
void exl3_down_rows(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) {
    basalt::log::error("basalt", "EXL3 experts: this engine was built without BASALT_EXL3");
    std::abort();
}
#endif

}  // namespace basalt::kernels::cpu
