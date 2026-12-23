// route_window_parity - the verify window's batched routing against the per-token calls, bit for bit.
//
// `moe_route_window` replaces n per-token (projection + top-k) pairs by one multi-column BF16 projection and one
// n-token top-k.  Speculative decoding is exact only if a token's route does not depend on how many tokens share
// its window, so both batched kernels must equal their one-token forms exactly - this checks that on random data
// shaped like the router (2560 -> 256, top-10) and like the shared-expert gate (2560 -> 1).
//
// The projection takes BF16 or F16 weights (bf16_gemv.hpp's W16; an EXL3 checkpoint's router is F16), and for each the
// batched columns equal the one-token calls.  An F16 matrix also matches a float64 reference to f32 rounding, and one
// whose values are BF16 values gives exactly the BF16 matrix's output: the two formats run the same arithmetic.
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
uint16_t bf16(float f) { uint32_t i; std::memcpy(&i, &f, 4); return (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16); }
float f32_of_bf16(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

// the F16 checks for one shape: cols == one-token calls, the float64 reference, and F16-of-BF16 == BF16
int f16_checks(int N, int n_out, int T, std::mt19937& rng) {
    namespace K = basalt::kernels;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> wh((size_t) n_out * N), wb((size_t) n_out * N), wbh((size_t) n_out * N);
    std::vector<float> x((size_t) T * N);
    for (auto& v : wh) v = K::f16_from_f32(nd(rng) * 0.05f);
    for (size_t i = 0; i < wb.size(); ++i) {   // BF16 values an F16 holds exactly (normal range, 8 significant bits)
        float v;
        do { v = f32_of_bf16(bf16(nd(rng) * 0.05f)); } while (v != 0.0f && (std::fabs(v) < 6.2e-5f || K::f32_from_f16(K::f16_from_f32(v)) != v));
        wb[i] = bf16(v);
        wbh[i] = K::f16_from_f32(v);
    }
    for (auto& v : x) v = nd(rng);
    uint16_t *dwh, *dwb, *dwbh; float *dx, *dy1, *dyn, *dyb;
    const size_t ny = (size_t) T * n_out;
    ck(cudaMalloc(&dwh, wh.size() * 2), "wh"); ck(cudaMalloc(&dwb, wb.size() * 2), "wb"); ck(cudaMalloc(&dwbh, wbh.size() * 2), "wbh");
    ck(cudaMalloc(&dx, x.size() * 4), "x"); ck(cudaMalloc(&dy1, ny * 4), "y1"); ck(cudaMalloc(&dyn, ny * 4), "yn");
    ck(cudaMalloc(&dyb, ny * 4), "yb");
    ck(cudaMemcpy(dwh, wh.data(), wh.size() * 2, cudaMemcpyHostToDevice), "up wh");
    ck(cudaMemcpy(dwb, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice), "up wb");
    ck(cudaMemcpy(dwbh, wbh.data(), wbh.size() * 2, cudaMemcpyHostToDevice), "up wbh");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
    for (int t = 0; t < T; ++t)
        K::bf16_gemv_fp32_mmvf(dx + (size_t) t * N, dwh, K::W16::F16, dy1 + (size_t) t * n_out, N, n_out, nullptr);
    K::bf16_gemv_fp32_mmvf_cols(dx, dwh, K::W16::F16, dyn, N, n_out, T, nullptr);
    ck(cudaDeviceSynchronize(), "sync f16");
    std::vector<float> y1(ny), yn(ny), yb(ny), yh(ny);
    ck(cudaMemcpy(y1.data(), dy1, ny * 4, cudaMemcpyDeviceToHost), "down 1");
    ck(cudaMemcpy(yn.data(), dyn, ny * 4, cudaMemcpyDeviceToHost), "down n");
    int bad = 0;
    const bool same = std::memcmp(y1.data(), yn.data(), ny * 4) == 0;
    double worst = 0.0;
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < n_out; ++o) {
            double ref = 0.0, mag = 0.0;
            for (int i = 0; i < N; ++i) {
                const double p = (double) K::f32_from_f16(wh[(size_t) o * N + i]) * x[(size_t) t * N + i];
                ref += p;
                mag += std::fabs(p);
            }
            worst = std::max(worst, std::fabs(y1[(size_t) t * n_out + o] - ref) / (mag + 1e-30));
        }
    const bool close = worst < 1e-5;   // N = 2560 f32 FMAs: a few ulps of the magnitude sum
    std::printf("  f16 cols   n_out %3d  T %d  %s; vs float64 worst %.2e of |w.x|%s\n", n_out, T,
                same ? "bit-identical" : "*** DIFFERS ***", worst, close ? "" : "  *** TOO FAR ***");
    if (!same) ++bad;
    if (!close) ++bad;
    K::bf16_gemv_fp32_mmvf_cols(dx, dwb, K::W16::Bf16, dyb, N, n_out, T, nullptr);
    K::bf16_gemv_fp32_mmvf_cols(dx, dwbh, K::W16::F16, dyn, N, n_out, T, nullptr);
    ck(cudaDeviceSynchronize(), "sync same values");
    ck(cudaMemcpy(yb.data(), dyb, ny * 4, cudaMemcpyDeviceToHost), "down b");
    ck(cudaMemcpy(yh.data(), dyn, ny * 4, cudaMemcpyDeviceToHost), "down h");
    const bool one = std::memcmp(yb.data(), yh.data(), ny * 4) == 0;
    std::printf("  f16 = bf16 n_out %3d  T %d  %s\n", n_out, T, one ? "bit-identical" : "*** DIFFERS ***");
    if (!one) ++bad;
    cudaFree(dwh); cudaFree(dwb); cudaFree(dwbh); cudaFree(dx); cudaFree(dy1); cudaFree(dyn); cudaFree(dyb);
    return bad;
}
}  // namespace

int main() {
    const int N = 2560, E = 256, K = 10;
    int bad = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int n_out : {E, 1}) {
        for (int T : {2, 3, 4, 6}) {
            std::vector<uint16_t> w((size_t) n_out * N);
            std::vector<float> x((size_t) T * N);
            for (auto& v : w) v = bf16(nd(rng) * 0.05f);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw; float *dx, *dy1, *dyn;
            ck(cudaMalloc(&dw, w.size() * 2), "w"); ck(cudaMalloc(&dx, x.size() * 4), "x");
            ck(cudaMalloc(&dy1, (size_t) T * n_out * 4), "y1"); ck(cudaMalloc(&dyn, (size_t) T * n_out * 4), "yn");
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < T; ++t)
                basalt::kernels::bf16_gemv_fp32_mmvf(dx + (size_t) t * N, dw, basalt::kernels::W16::Bf16, dy1 + (size_t) t * n_out, N,
                                                     n_out, nullptr);
            basalt::kernels::bf16_gemv_fp32_mmvf_cols(dx, dw, basalt::kernels::W16::Bf16, dyn, N, n_out, T, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<float> y1((size_t) T * n_out), yn((size_t) T * n_out);
            ck(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost), "down 1");
            ck(cudaMemcpy(yn.data(), dyn, yn.size() * 4, cudaMemcpyDeviceToHost), "down n");
            const bool same = std::memcmp(y1.data(), yn.data(), y1.size() * 4) == 0;
            std::printf("  mmvf cols  n_out %3d  T %d  %s\n", n_out, T, same ? "bit-identical" : "*** DIFFERS ***");
            if (!same) ++bad;
            if (n_out == E) {
                int *i1, *in_; float *w1, *wn;
                ck(cudaMalloc(&i1, (size_t) T * K * 4), "i1"); ck(cudaMalloc(&in_, (size_t) T * K * 4), "in");
                ck(cudaMalloc(&w1, (size_t) T * K * 4), "w1"); ck(cudaMalloc(&wn, (size_t) T * K * 4), "wn");
                for (int t = 0; t < T; ++t)
                    basalt::kernels::router_top10(dy1 + (size_t) t * E, 1, E, K, i1 + t * K, w1 + t * K, nullptr);
                basalt::kernels::router_top10(dy1, T, E, K, in_, wn, nullptr);
                ck(cudaDeviceSynchronize(), "sync top");
                std::vector<int> a((size_t) T * K), b((size_t) T * K);
                std::vector<float> fa((size_t) T * K), fb((size_t) T * K);
                ck(cudaMemcpy(a.data(), i1, a.size() * 4, cudaMemcpyDeviceToHost), "ids1");
                ck(cudaMemcpy(b.data(), in_, b.size() * 4, cudaMemcpyDeviceToHost), "idsn");
                ck(cudaMemcpy(fa.data(), w1, fa.size() * 4, cudaMemcpyDeviceToHost), "w1");
                ck(cudaMemcpy(fb.data(), wn, fb.size() * 4, cudaMemcpyDeviceToHost), "wn");
                const bool s2 = a == b && std::memcmp(fa.data(), fb.data(), fa.size() * 4) == 0;
                std::printf("  top10 n    T %d            %s\n", T, s2 ? "bit-identical" : "*** DIFFERS ***");
                if (!s2) ++bad;
                cudaFree(i1); cudaFree(in_); cudaFree(w1); cudaFree(wn);
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy1); cudaFree(dyn);
            bad += f16_checks(N, n_out, T, rng);
        }
    }
    std::printf(bad ? "route_window_parity: %d FAILURES\n" : "route_window_parity OK\n", bad);
    return bad ? 1 : 0;
}
