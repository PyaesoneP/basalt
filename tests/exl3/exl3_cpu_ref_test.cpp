// tests/exl3/exl3_cpu_ref_test.cpp - the EXL3 CPU kernels (src/kernels/vendor/exl3/exl3_cpu.cpp) against tools/exl3_ref.py's
// fixtures (python tools/exl3_ref.py fixtures tests/fixtures/exl3): every tier this CPU runs, integer and half K,
// one and several activations, the split-K pieces.  The CPU keeps the codebook's affine form without the FP16
// rounding of each weight, so it matches the float64 reference to ~1e-3, not bit for bit.
//
//   exl3_cpu_ref_test <fixture.bin>...       exit 0 = pass, 1 = fail
#include "basalt/kernels/vendor/exl3/exl3_cpu.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

using namespace basalt::kernels::exl3k::cpu;

namespace {
struct Fix {
    int k = 0, n = 0, K = 0, ncol = 0;
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh;
    std::vector<float> x, y;
};
int words_of(int K) { return K <= 8 ? 8 * K : 4 * (2 * (K - 10) + 1); }
bool load(const char* path, Fix& f) {
    std::ifstream in(path, std::ios::binary);
    int32_t h[4];
    if (!in.read((char*) h, sizeof h)) return false;
    f.k = h[0], f.n = h[1], f.K = h[2], f.ncol = h[3];
    f.tr.resize((size_t) (f.k / 16) * (f.n / 16) * words_of(f.K));
    f.suh.resize(f.k);
    f.svh.resize(f.n);
    f.x.resize((size_t) f.ncol * f.k);
    f.y.resize((size_t) f.ncol * f.n);
    in.read((char*) f.tr.data(), f.tr.size() * 4);
    in.read((char*) f.suh.data(), f.suh.size() * 2);
    in.read((char*) f.svh.data(), f.svh.size() * 2);
    in.read((char*) f.x.data(), f.x.size() * 4);
    in.read((char*) f.y.data(), f.y.size() * 4);
    return (bool) in;
}
double rel(const float* a, const float* b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        num += (double) (a[i] - b[i]) * (a[i] - b[i]);
        den += (double) b[i] * b[i];
    }
    return std::sqrt(num / (den > 0 ? den : 1));
}
}  // namespace

int main(int argc, char** argv) {
    int fails = 0;
    std::printf("exl3 cpu tier %d\n", exl3_cpu_tier());
    for (int a = 1; a < argc; ++a) {
        Fix f;
        if (!load(argv[a], f)) {
            std::printf("FAIL %s: cannot read\n", argv[a]);
            ++fails;
            continue;
        }
        Exl3Part m;
        m.trellis = f.tr.data();
        m.suh = f.suh.data();
        m.svh = f.svh.data();
        m.k = f.k, m.n = f.n, m.K = f.K;
        std::vector<float> xh((size_t) f.ncol * f.k), xs(f.ncol), y((size_t) f.ncol * f.n);
        for (int c = 0; c < f.ncol; ++c) xs[c] = exl3_cpu_prepare(m, &f.x[(size_t) c * f.k], &xh[(size_t) c * f.k]);
        double worst = 0;
        // one activation at a time, every tier this CPU runs
        for (int tier = 0; tier <= 2; ++tier) {
            bool ran = true;
            for (int c = 0; c < f.ncol && ran; ++c) {
                for (int c0 = 0; c0 < f.n; c0 += 128) {
                    float acc[128];
                    const float* xp = &xh[(size_t) c * f.k];
                    float* ap = acc;
                    if (!exl3_cpu_band_acc_on(tier, m, &xp, 1, c0, 0, f.k / 16, &ap)) {
                        ran = false;
                        break;
                    }
                    exl3_cpu_band_out(m, acc, xs[c], c0, &y[(size_t) c * f.n + c0]);
                }
            }
            if (!ran) continue;
            const double e = rel(y.data(), f.y.data(), (int) y.size());
            worst = std::max(worst, e);
            // several activations at once, and the split-K pieces summed (rows_acc_n over two halves)
            if (tier == exl3_cpu_tier()) {
                std::vector<const float*> xp(f.ncol);
                std::vector<float> acc((size_t) f.ncol * f.n), acc2((size_t) f.ncol * f.n);
                std::vector<float*> ap(f.ncol), ap2(f.ncol);
                for (int c = 0; c < f.ncol; ++c) {
                    xp[c] = &xh[(size_t) c * f.k];
                    ap[c] = &acc[(size_t) c * f.n];
                    ap2[c] = &acc2[(size_t) c * f.n];
                }
                const int half = f.k / 32;
                exl3_cpu_rows_acc_n(m, xp.data(), f.ncol, 0, half, ap.data());
                exl3_cpu_rows_acc_n(m, xp.data(), f.ncol, half, f.k / 16, ap2.data());
                std::vector<float> y2((size_t) f.ncol * f.n);
                for (int c = 0; c < f.ncol; ++c)
                    for (int c0 = 0; c0 < f.n; c0 += 128) {
                        float s[128];
                        for (int i = 0; i < 128; ++i) s[i] = ap[c][c0 + i] + ap2[c][c0 + i];
                        exl3_cpu_band_out(m, s, xs[c], c0, &y2[(size_t) c * f.n + c0]);
                    }
                worst = std::max(worst, rel(y2.data(), f.y.data(), (int) y2.size()));
                // the GEMM's scratch: 64-byte aligned (its vector loads and stores are aligned ones)
                std::vector<float> wcv(exl3_cpu_gemm_scratch() + 16);
                float* wc = (float*) (((uintptr_t) wcv.data() + 63) & ~(uintptr_t) 63);
                exl3_cpu_band_gemm(m, xp.data(), f.ncol, 0, f.n / 128, ap.data(), wc);
                for (int c = 0; c < f.ncol; ++c)
                    for (int c0 = 0; c0 < f.n; c0 += 128)
                        exl3_cpu_band_out(m, ap[c] + c0, xs[c], c0, &y2[(size_t) c * f.n + c0]);
                worst = std::max(worst, rel(y2.data(), f.y.data(), (int) y2.size()));
            }
        }
        const bool ok = worst < 2e-3;
        fails += !ok;
        std::printf("%s %s: K code %d, k %d n %d, worst relative error %.2e\n", ok ? "ok  " : "FAIL", argv[a], f.K,
                    f.k, f.n, worst);
    }
    return fails ? 1 : 0;
}
