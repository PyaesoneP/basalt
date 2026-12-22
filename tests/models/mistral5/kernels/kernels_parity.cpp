// tests/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (basalt/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the wide residual: read_norm, write_streams; the glue: relu2, latent_combine, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_prep and gdp_scan (one call against row by row, bitwise), gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk
//   4. the vision glue: v_qkv_rope, v_softmax_bf16, v_unfold2, v_swiglu
//   5. the prompt path's routed experts by runs: a run's pairs a piece at a time (clip_bounds) against all at once,
//      its latent rows quantized a chunk at a time (quantize_tokens_at) against all at once - bitwise
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The largest |got - ref| / (|ref| + floor) over the values.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, double floor) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + floor));
    return m;
}

float bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return x;   // a NaN stays a NaN
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}
float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class F>
double time_us(F&& f, int reps = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// ---- 1. the wide residual and the glue -------------------------------------------------------------------------------
void test_residual() {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = rnd((size_t) R * kStreams * W, -2, 2, 1), lg = rnd(kStreams, -2, 2, 2), w = rnd(W, 0.5f, 1.5f, 3);
    auto up = rnd((size_t) R * W, -1, 1, 4), wl = rnd(kStreams, -1, 1, 5), rl = rnd(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    float* d_out = zeros<float>((size_t) R * W);
    read_norm(d_st, d_lg, d_w, eps, R, W, d_out, nullptr);
    std::vector<double> ref((size_t) R * W);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < W; ++i) {
            double v = 0;
            for (int s = 0; s < kStreams; ++s) v += sig(lg[s]) * st[((size_t) r * kStreams + s) * W + i];
            ref[(size_t) r * W + i] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / W + eps);
        for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * w[i];
    }
    expect(rel_err(host(d_out, ref.size()), ref, 1e-2) < 1e-4, "read_norm");
    write_streams(d_st, d_up, d_wl, d_rl, mf, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * up[(size_t) r * W + i];
            }
    expect(rel_err(host(d_st, rs.size()), rs, 1e-2) < 1e-5, "write_streams");

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    relu2(d_x, d_y, (int64_t) x.size(), 16.f, nullptr);
    std::vector<double> r2(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        r2[i] = v * v;
    }
    expect(rel_err(host(d_y, r2.size()), r2, 1e-3) < 1e-5, "relu2");

    // latent_combine over k = 10 slots of 768
    const int K = 10, L = 768;
    auto e = rnd((size_t) R * K * L, -1, 1, 8), wr = rnd((size_t) R * K, 0, 1, 9), nm = rnd(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm), *d_lc = zeros<float>((size_t) R * L);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    expect(rel_err(host(d_lc, lc.size()), lc, 1e-2) < 1e-4, "latent_combine");

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_e, (void*) d_wr, (void*) d_nm, (void*) d_lc, (void*) d_he,
                    (void*) d_hh, (void*) d_cat})
        cudaFree(p);
}

// ---- 2. the DeltaProduct --------------------------------------------------------------------------------------------
void test_gdp() {
    GdpShape s;
    s.heads = 4;   // the release's 24 heads are 24 of these; fewer keep the host reference short
    const int R = 37, C = s.conv_cols(), H = s.heads, N = s.n, ABW = H * (1 + N);
    const int64_t ld = C + 64;
    auto proj = rnd((size_t) R * ld, -1, 1, 21), w = rnd((size_t) C * s.conv, -0.5f, 0.5f, 22);
    auto st0 = rnd((size_t) (s.conv - 1) * C, -1, 1, 23);
    auto ab = rnd((size_t) R * ABW, -2, 2, 24), alog = rnd(H, -1, 1, 25), dtb = rnd(H, -1, 1, 26);
    auto S0 = rnd((size_t) H * kGdpV * kGdpK, -0.2f, 0.2f, 27);
    float *d_proj = dev(proj), *d_w = dev(w), *d_st0 = dev(st0), *d_ab = dev(ab), *d_al = dev(alog), *d_dt = dev(dtb);
    float* d_conv = zeros<float>((size_t) R * C);
    gdp_conv(d_proj, ld, d_w, d_st0, R, s, d_conv, nullptr);
    const auto conv = host(d_conv, (size_t) R * C);
    std::vector<double> cref((size_t) R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                a += (double) w[(size_t) c * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + c] : st0[(size_t) (s.conv - 1 + t) * C + c]);
            }
            cref[(size_t) r * C + c] = a * sig(a);
        }
    expect(rel_err(conv, cref, 1e-2) < 1e-5, "gdp_conv");

    // the scan: FP64 reference from the GPU's conv rows
    std::vector<double> S(S0.begin(), S0.end()), oref((size_t) R * H * kGdpV);
    const int qc = H * kGdpK, kc = H * N * kGdpK;
    for (int r = 0; r < R; ++r) {
        const float* cr = conv.data() + (size_t) r * C;
        for (int h = 0; h < H; ++h) {
            const double sp = std::log1p(std::exp((double) ab[(size_t) r * ABW + h] + dtb[h]));
            const double decay = std::exp(-std::exp((double) alog[h]) * sp);
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const float* kr = cr + qc + ((size_t) h * N + j) * kGdpK;
                double kk = 0;
                for (int i = 0; i < kGdpK; ++i) kk += (double) kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(kk + 1e-6);
                const double beta = sig(ab[(size_t) r * ABW + H + h * N + j]);
                for (int v = 0; v < kGdpV; ++v) {
                    double sk = 0;
                    for (int i = 0; i < kGdpK; ++i) sk += Sh[v * kGdpK + i] * kr[i] * kinv;
                    const double d = beta * (cr[qc + kc + ((size_t) h * N + j) * kGdpV + v] - sk);
                    for (int i = 0; i < kGdpK; ++i) Sh[v * kGdpK + i] += d * kr[i] * kinv;
                }
            }
            const float* qr = cr + (size_t) h * kGdpK;
            double qq = 0;
            for (int i = 0; i < kGdpK; ++i) qq += (double) qr[i] * qr[i];
            const double qinv = 1.0 / std::sqrt(qq + 1e-6);
            for (int v = 0; v < kGdpV; ++v) {
                double o = 0;
                for (int i = 0; i < kGdpK; ++i) o += Sh[v * kGdpK + i] * qr[i] * qinv;
                oref[((size_t) r * H + h) * kGdpV + v] = o / std::sqrt((double) kGdpK);
            }
        }
    }
    float* d_S = dev(S0);
    float* d_out = zeros<float>((size_t) R * H * kGdpV);
    gdp_prep(d_conv, d_ab, ABW, d_al, d_dt, R, s, nullptr);
    gdp_scan(d_conv, d_ab, ABW, d_S, d_S, R, s, d_out, nullptr);
    const auto out = host(d_out, oref.size());
    expect(rel_err(out, oref, 1e-2) < 1e-3, "gdp_scan output");
    expect(rel_err(host(d_S, S.size()), S, 1e-2) < 1e-3, "gdp_scan state");
    // row by row from the same state: the same bits
    float* d_S1 = dev(S0);
    float* d_o1 = zeros<float>(oref.size());
    for (int r = 0; r < R; ++r)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_S1, d_S1, 1, s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan row by row is bitwise the call");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan state row by row is bitwise the call");

    // the gated group norm
    auto gate = rnd((size_t) R * ld, -2, 2, 28), gw = rnd((size_t) H * kGdpV, 0.5f, 1.5f, 29);
    float *d_g = dev(gate), *d_gw = dev(gw), *d_y = zeros<float>(oref.size());
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, d_y, nullptr);
    std::vector<double> yref(oref.size());
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h) {
            double t[kGdpV], ss = 0;
            for (int v = 0; v < kGdpV; ++v) {
                const double g = gate[(size_t) r * ld + h * kGdpV + v];
                t[v] = out[((size_t) r * H + h) * kGdpV + v] * g * sig(g);
                ss += t[v] * t[v];
            }
            for (int v = 0; v < kGdpV; ++v) yref[((size_t) r * H + h) * kGdpV + v] = t[v] / std::sqrt(ss / kGdpV + 1e-5) * gw[h * kGdpV + v];
        }
    expect(rel_err(host(d_y, yref.size()), yref, 1e-2) < 1e-4, "gdp_gate_norm");

    // microbench: a 2,048-row chunk of the release's 24 heads
    GdpShape full;
    const int RB = 2048, CB = full.conv_cols(), AB = full.heads * (1 + full.n);
    float *b_conv = dev(rnd((size_t) RB * CB, -1, 1, 30)), *b_ab = dev(rnd((size_t) RB * AB, -2, 2, 31));
    float *b_al = dev(rnd(full.heads, -1, 1, 32)), *b_dt = dev(rnd(full.heads, -1, 1, 33));
    float *b_S = zeros<float>((size_t) full.heads * kGdpV * kGdpK), *b_o = zeros<float>((size_t) RB * full.heads * kGdpV);
    gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr);
    std::printf("bench gdp_prep 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_prep(b_conv, b_ab, AB, b_al, b_dt, RB, full, nullptr); }, 5));
    std::printf("bench gdp_scan 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    for (void* p : {(void*) d_proj, (void*) d_w, (void*) d_st0, (void*) d_ab, (void*) d_al, (void*) d_dt, (void*) d_conv,
                    (void*) d_S, (void*) d_out, (void*) d_S1, (void*) d_o1, (void*) d_g, (void*) d_gw, (void*) d_y,
                    (void*) b_conv, (void*) b_ab, (void*) b_al, (void*) b_dt, (void*) b_S, (void*) b_o})
        cudaFree(p);
}

// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

// The indexer at a long context: keys prepared from random projections, the last rows of a 1,048,576-key cache scored
// and their top 2,048 taken as a prompt chunk's pass does; the selection against a stable sort of the same scores.
void test_idx_long(const float* d_kn, const float* d_kb) {
    const int ih = 4, top = 2048, BR = 32;
    const int64_t BK = 1 << 20, tile = 1 << 16;
    SdsaCache c;
    c.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
    float* d_tkw = zeros<float>((size_t) tile * (kIdxDim + ih));
    float* d_tq = zeros<float>((size_t) tile * ih * kIdxDim);
    float *d_qf = zeros<float>((size_t) tile * ih * kIdxDim), *d_qw = zeros<float>((size_t) tile * ih);
    std::vector<int32_t> tp((size_t) tile);
    int32_t* d_tp = zeros<int32_t>((size_t) tile);
    for (int64_t t0 = 0; t0 < BK; t0 += tile) {
        const auto kw = rnd((size_t) tile * (kIdxDim + ih), -2, 2, 60 + (unsigned) (t0 / tile));
        cudaMemcpy(d_tkw, kw.data(), kw.size() * 4, cudaMemcpyHostToDevice);
        std::iota(tp.begin(), tp.end(), (int32_t) t0);
        cudaMemcpy(d_tp, tp.data(), tp.size() * 4, cudaMemcpyHostToDevice);
        idx_prepare(d_tq, d_tkw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_tp, (int) tile, ih, 0.125f, c, d_qf, d_qw, nullptr);
    }
    // the queries: the last BR positions
    const auto q = rnd((size_t) BR * ih * kIdxDim, -2, 2, 59);
    cudaMemcpy(d_tq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    std::iota(tp.begin(), tp.begin() + BR, (int32_t) (BK - BR));
    cudaMemcpy(d_tp, tp.data(), (size_t) BR * 4, cudaMemcpyHostToDevice);
    const auto kw = rnd((size_t) BR * (kIdxDim + ih), -2, 2, 58);
    cudaMemcpy(d_tkw, kw.data(), kw.size() * 4, cudaMemcpyHostToDevice);
    idx_prepare(d_tq, d_tkw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_tp, BR, ih, 0.125f, c, d_qf, d_qw, nullptr);
    float* d_sc = zeros<float>((size_t) BR * BK);
    int32_t* d_sel = zeros<int32_t>((size_t) BR * top);
    idx_scores(d_qf, d_qw, d_tp, BR, ih, top, c, BK, d_sc, BK, nullptr);
    idx_topk(d_sc, BK, d_tp, BR, top, BK, d_sel, nullptr);
    const auto sc = host(d_sc, (size_t) BR * BK);
    const auto sel = host(d_sel, (size_t) BR * top);
    bool ok = true;
    for (int r = 0; r < BR; r += 7) {
        const int64_t n = BK - BR + r + 1;
        std::vector<int> k((size_t) n);
        std::iota(k.begin(), k.end(), 0);
        const float* s = sc.data() + (size_t) r * BK;
        std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return s[a] > s[b]; });
        k.resize(top);
        std::sort(k.begin(), k.end());
        ok = ok && std::equal(k.begin(), k.end(), sel.begin() + (size_t) r * top);
    }
    expect(ok, "idx_topk over 1,048,576 keys");
    {   // rows built to stress the choice: ties everywhere, ties across the CTAs' segments, more keys at a digit than
        // a segment keeps, a row just past top_k split over every CTA, an odd tail, signed zeros and NaN
        const int SR = 8;
        std::vector<float> ss((size_t) SR * BK, 0.f);
        std::vector<int32_t> sp(SR, (int32_t) (BK - 1));
        std::mt19937 g(71);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for (int64_t i = 0; i < BK; ++i) {
            ss[0 * BK + i] = u(g);
            ss[1 * BK + i] = 0.f;
            ss[2 * BK + i] = (float) (i % 3);
            ss[3 * BK + i] = (g() % 1000 == 0) ? 1.f + u(g) : 0.f;
            ss[4 * BK + i] = (i & 1) ? -0.f : (g() % 4 == 0 ? -1.f : 0.f);
            ss[5 * BK + i] = (g() % 997 == 0) ? std::numeric_limits<float>::quiet_NaN() : u(g);
            ss[6 * BK + i] = std::round(u(g) * 4.f);
            ss[7 * BK + i] = u(g) * 1e-3f;
        }
        sp[6] = top + 52;           // just past top_k, over every CTA
        sp[7] = (int32_t) (BK - 6); // a tail not a multiple of four
        float* d_ss = dev(ss);
        int32_t* d_sp = dev(sp);
        idx_topk(d_ss, BK, d_sp, SR, top, BK, d_sel, nullptr);
        const auto got = host(d_sel, (size_t) SR * top);
        const auto key = [](float f) {
            uint32_t u32;
            std::memcpy(&u32, &f, 4);
            return (u32 & 0x80000000u) ? ~u32 : (u32 | 0x80000000u);
        };
        bool sok = true;
        for (int r = 0; r < SR; ++r) {
            const int64_t n = (int64_t) sp[r] + 1;
            const float* row = ss.data() + (size_t) r * BK;
            std::vector<int> k((size_t) n);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return key(row[a]) > key(row[b]); });
            k.resize(top);
            std::sort(k.begin(), k.end());
            const bool same = std::equal(k.begin(), k.end(), got.begin() + (size_t) r * top);
            if (!same) std::printf("idx_topk stress row %d differs\n", r);
            sok = sok && same;
        }
        expect(sok, "idx_topk stress rows (ties, signed zeros, NaN, short and odd rows)");
        cudaFree(d_ss);
        cudaFree(d_sp);
    }
    const double us_s = time_us([&] { idx_scores(d_qf, d_qw, d_tp, BR, ih, top, c, BK, d_sc, BK, nullptr); }, 5);
    const double us_t = time_us([&] { idx_topk(d_sc, BK, d_tp, BR, top, BK, d_sel, nullptr); }, 5);
    const double sb = (double) BR * BK * 4;   // the scores, written once and read per pass
    std::printf("bench idx_scores %d rows x %lld keys: %.0f us (%.0f GB/s of scores written, %.0f GB/s of keys read)\n", BR,
                (long long) BK, us_s, sb / us_s / 1e3, (double) BK * kIdxRowBytes / us_s / 1e3);
    std::printf("bench idx_topk %d rows x %lld keys: %.0f us (%.0f GB/s of scores read once)\n", BR, (long long) BK, us_t,
                sb / us_t / 1e3);
    for (void* p : {(void*) c.idx, (void*) d_tkw, (void*) d_tq, (void*) d_qf, (void*) d_qw, (void*) d_tp, (void*) d_sc,
                    (void*) d_sel})
        cudaFree(p);
}

void test_sdsa(KvFmt fmt) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 300, heads = 16, D = kSdsaHeadDim, topk = 64, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 63, 64, 150, 298, 299};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, topk, P));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += bf16_round(q[((size_t) r * heads + h) * D + i]) * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    // the query rounds to BF16 and each probability x value scale to BF16: a few parts in a thousand of the values' scale
    const double aerr = rel_err(o, oref, 1.0);
    std::printf("sdsa_attend %s: max rel err %.2e\n", tag, aerr);
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");
    {   // the rows from position 100 on in mapped RAM (--kv-resident): the same rows, the same bits
        const size_t rb = kv_row_bytes(fmt);
        SdsaCache h = c;
        h.card_rows = 100;
        h.kv = zeros<uint8_t>(100 * rb);
        cudaHostAlloc((void**) &h.kv_host, (size_t) (P - 100) * rb, cudaHostAllocMapped);
        kv_store(d_kv, d_kv + D, ld, d_pos, P, h, nullptr);
        sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, h, P, scr, d_o, nullptr);
        const auto split = host(d_o, (size_t) R * heads * D);
        const auto card = host(h.kv, 100 * rb);
        expect(std::equal(card.begin(), card.end(), rows.begin()) && std::equal(h.kv_host, h.kv_host + (size_t) (P - 100) * rb, rows.begin() + 100 * rb),
               "kv_store split between the card and RAM");
        expect(split == o, "sdsa_attend over split rows is bitwise the card's");
        cudaFree(h.kv);
        cudaFreeHost(h.kv_host);
    }

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = P;
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = host(d_sc, (size_t) P * lds);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        expect(rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1) < 1e-4, "idx_scores");
        {   // a row alone: the same bits
            float* d_one = zeros<float>((size_t) lds);
            bool same_s = true;
            for (int r = itop; r < P; r += 37) {
                idx_scores(d_qf + (size_t) r * ih * kIdxDim, d_qw + (size_t) r * ih, d_pos + r, 1, ih, itop, c, P, d_one, lds, nullptr);
                const auto one = host(d_one, (size_t) r + 1);
                same_s = same_s && std::equal(one.begin(), one.end(), sc.begin() + (size_t) r * lds);
            }
            expect(same_s, "idx_scores row alone is bitwise the window");
            cudaFree(d_one);
        }
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        {   // a score stride that is odd, and one that is not a multiple of four (--max-context's own when a prompt
            // passes its largest power of two): the same scores and choices as the stride of P
            bool same_s = true, same_k = true;
            for (const int64_t lo : {(int64_t) P + 1, (int64_t) P + 2}) {
                float* d_so = zeros<float>((size_t) P * lo);
                int32_t* d_ko = zeros<int32_t>((size_t) P * itop);
                idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_so, lo, nullptr);
                idx_topk(d_so, lo, d_pos, P, itop, P, d_ko, nullptr);
                const auto so = host(d_so, (size_t) P * lo);
                for (int r = 0; r < P; ++r)
                    same_s = same_s && std::equal(so.begin() + (size_t) r * lo, so.begin() + (size_t) r * lo + r + 1,
                                                  sc.begin() + (size_t) r * lds);
                same_k = same_k && host(d_ko, (size_t) P * itop) == isel;
                cudaFree(d_so);
                cudaFree(d_ko);
            }
            expect(same_s, "idx_scores at strides P + 1 and P + 2 is bitwise the stride P");
            expect(same_k, "idx_topk at strides P + 1 and P + 2 is bitwise the stride P");
        }
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, 2048, BK));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, nullptr); }, 3));
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        test_idx_long(d_kn, d_kb);   // before the free: it prepares its keys with these norms
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, (void*) b_q, (void*) b_o, b_scr})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}

// ---- 4. the vision glue ---------------------------------------------------------------------------------------------
void test_vision() {
    const int gx = 6, gy = 4, rows = gx * gy, heads = 2, hd = 64;
    const float theta = 10000.f;
    auto qkv = rnd((size_t) rows * 3 * heads * hd, -2, 2, 61);
    float* d_qkv = dev(qkv);
    uint16_t *d_q = zeros<uint16_t>((size_t) rows * heads * hd), *d_k = zeros<uint16_t>((size_t) rows * heads * hd),
             *d_v = zeros<uint16_t>((size_t) rows * heads * hd);
    v_qkv_rope(d_qkv, rows, 0, gx, heads, hd, theta, d_q, d_k, d_v, nullptr);
    const auto q = host(d_q, (size_t) rows * heads * hd), v = host(d_v, (size_t) rows * heads * hd);
    // pair i of a head: (2i, 2i + 1); the first half of the pairs turn by the row, the second by the column, frequency
    // theta^(-2m / hd) with m = 2i (first half) or 2(i - half) + 1 (second half)
    double qerr = 0, verr = 0;
    const int half = hd / 4;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < hd / 2; ++i) {
                const int m = i < half ? 2 * i : 2 * (i - half) + 1;
                const double f = std::pow((double) theta, -2.0 * m / hd), a = (i < half ? r / gx : r % gx) * f;
                const double x0 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i], x1 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i + 1];
                const double y0 = x0 * std::cos(a) - x1 * std::sin(a), y1 = x0 * std::sin(a) + x1 * std::cos(a);
                const size_t at = ((size_t) r * heads + h) * hd + 2 * i;
                qerr = std::max({qerr, std::fabs(bf16(q[at]) - y0), std::fabs(bf16(q[at + 1]) - y1)});
                verr = std::max(verr, (double) std::fabs(bf16(v[at]) - qkv[(size_t) r * 3 * heads * hd + 2 * heads * hd + h * hd + 2 * i]));
            }
    expect(qerr < 0.02 && verr < 0.01, "v_qkv_rope");

    auto s = rnd(5 * 77, -8, 8, 62);
    float* d_s = dev(s);
    uint16_t* d_p = zeros<uint16_t>(s.size());
    v_softmax_bf16(d_s, 5, 77, d_p, nullptr);
    const auto p = host(d_p, s.size());
    double perr = 0;
    for (int r = 0; r < 5; ++r) {
        double mx = -1e300, sum = 0;
        for (int i = 0; i < 77; ++i) mx = std::max(mx, (double) s[r * 77 + i]);
        for (int i = 0; i < 77; ++i) sum += std::exp(s[r * 77 + i] - mx);
        for (int i = 0; i < 77; ++i) perr = std::max(perr, std::fabs(bf16(p[r * 77 + i]) - std::exp(s[r * 77 + i] - mx) / sum));
    }
    expect(perr < 4e-3, "v_softmax_bf16");

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    auto gu = rnd(3 * 2 * 40, -4, 4, 63);
    float* d_gu = dev(gu);
    uint16_t* d_h = zeros<uint16_t>(3 * 40);
    v_swiglu(d_gu, 3, 40, d_h, nullptr);
    const auto hh = host(d_h, 3 * 40);
    double herr = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) {
            const double g = gu[r * 80 + i], ref = g * sig(g) * gu[r * 80 + 40 + i];
            herr = std::max(herr, std::fabs(bf16(hh[r * 40 + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
    expect(herr < 8e-3, "v_swiglu");
    for (void* x : {(void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_s, (void*) d_p, (void*) d_x, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(x);
}

// ---- the staged PCIe share: moe_stage's split, effective table and whole-line copy -------------------------------
// Routing (rows=2, k=4): token 0 routes 5 (on the card), 7 twice (a same-token duplicate: ineligible), 3 (no RAM
// copy); token 1 routes 7 once more, 9 and 11 (RAM copies at offsets 16 and 80 in their 128-byte lines), 5. The
// distinct misses are {7, 3, 9, 11} (m=4), the eligible firsts {9, 11} in routing order: stage_k[4] = 1 stages 11
// alone in slot 0, = 2 stages 9 then 11, = 0 stages nothing. The copy carries whole lines from the source's line
// start, the blob at its offset within the first line, and eff points at staging + that offset.
void test_moe_stage() {
    const int NE = 16, rows = 2, k = 4;
    const int64_t blob = 300, stride = moe_stage_stride(blob);
    std::vector<int32_t> ids{5, 7, 3, 7, 7, 9, 11, 5};
    std::vector<unsigned long long> tab(NE, 0);
    tab[5] = 0x1000000ull;
    tab[1] = 0x2000000ull;
    std::vector<uint8_t> pattern((size_t) NE * 1024);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = (uint8_t) (i * 31 + 7);
    uint8_t* d_src = dev(pattern);
    const unsigned long long base = reinterpret_cast<unsigned long long>(d_src);
    const int off_of[3] = {32, 16, 80};   // experts 7, 9, 11
    const int who[3] = {7, 9, 11};
    std::vector<unsigned long long> src(NE, 0);
    for (int i = 0; i < 3; ++i) src[(size_t) who[i]] = base + (unsigned long long) who[i] * 1024 + off_of[i];
    int32_t* d_ids = dev(ids);
    unsigned long long *d_tab = dev(tab), *d_src_tab = dev(src);
    uint8_t* d_stage = zeros<uint8_t>((size_t) 4 * stride);   // four slots of room, two ever staged here
    unsigned long long* d_eff = zeros<unsigned long long>(NE);
    int32_t* d_kind = zeros<int32_t>(rows * k);
    int32_t* d_masked = zeros<int32_t>(rows * k);
    const unsigned long long stage_addr = reinterpret_cast<unsigned long long>(d_stage);
    auto copied_bytes = [&](int e) {   // source pattern bytes the copy of expert e carries (whole lines)
        const unsigned long long s = src[(size_t) e];
        const size_t at = (size_t) ((s & ~127ull) - base);
        const size_t nb = (size_t) (((s + (unsigned long long) blob + 127ull) / 128ull - s / 128ull) * 128ull);
        return std::vector<uint8_t>(pattern.begin() + (ptrdiff_t) at, pattern.begin() + (ptrdiff_t) (at + nb));
    };
    auto run_case = [&](int64_t sel) {
        std::vector<int32_t> stk((size_t) kMoePairs + 1, 0);
        stk[4] = (int32_t) sel;   // m = 4 distinct misses
        int32_t* d_stk = dev(stk);
        cudaMemset(d_stage, 0xab, (size_t) 4 * stride);
        cudaMemset(d_eff, 0, (size_t) NE * 8);
        cudaMemset(d_kind, 0x5a, (size_t) rows * k * 4);
        moe_stage_plan(d_ids, rows, k, NE, d_tab, d_src_tab, d_stk, d_eff, d_stage, stride, d_kind, nullptr);
        moe_stage_copy(d_ids, rows, k, NE, d_tab, d_src_tab, d_stk, d_stage, stride, blob, 2, nullptr);
        cudaDeviceSynchronize();
        cudaFree(d_stk);
        return host(d_eff, NE);
    };
    {   // sel = 1: 11 alone, slot 0, at its source's line offset
        const auto eff = run_case(1);
        bool ok = eff[5] == tab[5] && eff[1] == tab[1] && eff[9] == 0 && eff[7] == 0 && eff[3] == 0 &&
                  eff[11] == stage_addr + (unsigned long long) off_of[2];
        expect(ok, "moe_stage eff sel=1");
        const auto want = copied_bytes(11);
        const auto got = host(d_stage, (size_t) stride);
        ok = std::memcmp(got.data(), want.data(), want.size()) == 0;
        for (size_t i = want.size(); i < (size_t) stride; ++i) ok = ok && got[i] == 0xab;
        expect(ok, "moe_stage copy sel=1 (whole lines, offset kept, slot 1 untouched)");
        const std::vector<int32_t> want_kind{0, -1, -1, -1, -1, -1, 1, 0};
        expect(host(d_kind, rows * k) == want_kind, "moe_stage kinds sel=1");
        mask_staged(d_ids, d_kind, rows * k, d_masked, nullptr);
        cudaDeviceSynchronize();
        const std::vector<int32_t> want_mask{-1, -1, -1, -1, -1, -1, 11, -1};
        expect(host(d_masked, rows * k) == want_mask, "mask_staged sel=1");
    }
    {   // sel = 2: 9 in slot 0, then 11, in routing order
        const auto eff = run_case(2);
        bool ok = eff[9] == stage_addr + (unsigned long long) off_of[1] &&
                  eff[11] == stage_addr + (unsigned long long) stride + (unsigned long long) off_of[2];
        expect(ok, "moe_stage eff sel=2");
        for (int s = 0; s < 2; ++s) {
            const auto want = copied_bytes(who[1 + s]);
            const auto got = host(d_stage + (size_t) s * stride, (size_t) stride);
            ok = std::memcmp(got.data(), want.data(), want.size()) == 0;
        }
        expect(ok, "moe_stage copy sel=2");
    }
    {   // sel = 0: eff is tab, staging untouched
        const auto eff = run_case(0);
        bool ok = eff == tab;
        const auto got = host(d_stage, (size_t) stride);
        for (uint8_t b : got) ok = ok && b == 0xab;
        expect(ok, "moe_stage sel=0");
    }
    for (void* p : {(void*) d_src, (void*) d_ids, (void*) d_tab, (void*) d_src_tab, (void*) d_stage, (void*) d_eff,
                    (void*) d_kind, (void*) d_masked})
        cudaFree(p);
}

// The fork/join pattern in a captured graph (the engine's shape): plan and the staged mask on the main stream, the
// copy forked onto a side stream between two events, the mask after the join. Captured once, replayed with a second
// routing written into the same ids buffer: the copy must be in the graph and must follow the new ids at replay.
void test_moe_stage_graph() {
    const int NE = 16, rows = 2, k = 4;
    const int64_t blob = 300, stride = moe_stage_stride(blob);
    std::vector<unsigned long long> tab(NE, 0);
    tab[5] = 0x1000000ull;
    std::vector<uint8_t> pattern((size_t) NE * 1024);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = (uint8_t) (i * 31 + 7);
    uint8_t* d_src = dev(pattern);
    const unsigned long long base = reinterpret_cast<unsigned long long>(d_src);
    std::vector<unsigned long long> src(NE, 0);
    for (int e : {9, 11}) src[(size_t) e] = base + (unsigned long long) e * 1024 + 16;
    std::vector<int32_t> stk((size_t) kMoePairs + 1, 0);
    stk[2] = 1, stk[4] = 1;
    uint8_t* d_stage = zeros<uint8_t>((size_t) 4 * stride);
    unsigned long long *d_tab = dev(tab), *d_src_tab = dev(src), *d_eff = zeros<unsigned long long>(NE);
    int32_t *d_stk = dev(stk), *d_kind = zeros<int32_t>(rows * k), *d_masked = zeros<int32_t>(rows * k);
    int32_t* d_ids = zeros<int32_t>(rows * k);
    cudaStream_t main_st = nullptr, side_st = nullptr;
    cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
    expect(cudaStreamCreateWithFlags(&main_st, cudaStreamNonBlocking) == cudaSuccess &&
               cudaStreamCreateWithFlags(&side_st, cudaStreamNonBlocking) == cudaSuccess &&
               cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming) == cudaSuccess &&
               cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming) == cudaSuccess,
           "moe_stage graph streams");
    auto body = [&] {
        moe_stage_plan(d_ids, rows, k, NE, d_tab, d_src_tab, d_stk, d_eff, d_stage, stride, d_kind, main_st);
        cudaEventRecord(fork_ev, main_st);
        cudaStreamWaitEvent(side_st, fork_ev, 0);
        moe_stage_copy(d_ids, rows, k, NE, d_tab, d_src_tab, d_stk, d_stage, stride, blob, 2, side_st);
        cudaEventRecord(join_ev, side_st);
        cudaStreamWaitEvent(main_st, join_ev, 0);
        mask_staged(d_ids, d_kind, rows * k, d_masked, main_st);
    };
    // first routing: token0 {9,5,3,7} token1 {11,5,3,7}: distinct misses {9,3,7,11} (m=4), eligible {9,11}, sel=1 -> 11
    std::vector<int32_t> ids_a{9, 5, 3, 7, 11, 5, 3, 7};
    cudaMemcpy(d_ids, ids_a.data(), ids_a.size() * 4, cudaMemcpyHostToDevice);
    cudaGraph_t graph = nullptr;
    cudaStreamBeginCapture(main_st, cudaStreamCaptureModeThreadLocal);
    body();
    expect(cudaStreamEndCapture(main_st, &graph) == cudaSuccess && graph != nullptr, "moe_stage graph capture");
    cudaGraphExec_t exec = nullptr;
    expect(graph != nullptr && cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess,
           "moe_stage graph instantiate");
    expect(cudaGraphLaunch(exec, main_st) == cudaSuccess, "moe_stage graph launch 1");
    cudaStreamSynchronize(main_st);
    cudaStreamSynchronize(side_st);
    const unsigned long long stage_addr = reinterpret_cast<unsigned long long>(d_stage);
    auto eff = host(d_eff, NE);
    expect(eff[11] == stage_addr + 16 && eff[9] == 0, "moe_stage graph eff replay 1");
    // second routing in the same buffer: token0 {9,5,3,7} token1 {9,5,3,7}: distinct misses {9,3,7} (m=3), eligible
    // {9} (11 not routed), so sel=1 stages 9: eff 9 at slot 0 offset 16, staging slot 0 holds 9's lines.
    std::vector<int32_t> ids_b{9, 5, 3, 7, 9, 5, 3, 7};
    stk[3] = 1;
    cudaMemcpy(d_stk, stk.data(), stk.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, ids_b.data(), ids_b.size() * 4, cudaMemcpyHostToDevice);
    expect(cudaGraphLaunch(exec, main_st) == cudaSuccess, "moe_stage graph launch 2");
    cudaStreamSynchronize(main_st);
    cudaStreamSynchronize(side_st);
    eff = host(d_eff, NE);
    expect(eff[9] == stage_addr + 16 && eff[11] == 0, "moe_stage graph eff replay 2 (copy followed new ids)");
    const std::vector<int32_t> want_kind{1, 0, -1, -1, 1, 0, -1, -1};
    expect(host(d_kind, rows * k) == want_kind, "moe_stage graph kinds replay 2");
    const auto got = host(d_stage, (size_t) stride);
    const unsigned long long s9 = src[9];
    const size_t at = (size_t) ((s9 & ~127ull) - base);
    const size_t nb = (size_t) (((s9 + (unsigned long long) blob + 127ull) / 128ull - s9 / 128ull) * 128ull);
    expect(std::memcmp(got.data(), pattern.data() + at, nb) == 0, "moe_stage graph copy replay 2");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(main_st);
    cudaStreamDestroy(side_st);
    cudaEventDestroy(fork_ev);
    cudaEventDestroy(join_ev);
    for (void* p : {(void*) d_src, (void*) d_ids, (void*) d_tab, (void*) d_src_tab, (void*) d_eff, (void*) d_stk,
                    (void*) d_kind, (void*) d_masked, (void*) d_stage})
        cudaFree(p);
}

}  // namespace

// ---- 5. the routed experts by runs --------------------------------------------------------------------------------
// The prompt path's run: 300 rows' top-4 of 8 experts (rows 100..131 a short chunk's, -1), latent rows quantized in two
// calls into planes of 320 rows, the pairs' hidden rows 384 at a time (pieces cut experts mid-run) - against the run in
// one piece from planes quantized at once. Each pair's bits are its own: the two match bitwise.
void test_moe_runs() {
    namespace mxp = basalt::prefill::mxfp8;
    namespace bk = basalt::kernels;
    const int NE = 8, k = 4, rows = 300, act_rows = 320, LT = 256, F = 512, Q = 384, P = rows * k;
    {   // clip_bounds
        const std::vector<int32_t> b{0, 3, 3, 9, 20};
        int32_t *d_b = dev(b), *d_o = zeros<int32_t>(5);
        clip_bounds(d_b, 4, 3, 10, d_o, nullptr);
        expect(host(d_o, 5) == std::vector<int32_t>({0, 0, 0, 6, 10}), "clip_bounds");
        cudaFree(d_b);
        cudaFree(d_o);
    }
    std::mt19937 gen(77);
    std::vector<int32_t> ids((size_t) P);
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> e(NE);
        std::iota(e.begin(), e.end(), 0);
        std::shuffle(e.begin(), e.end(), gen);
        for (int j = 0; j < k; ++j) ids[(size_t) r * k + j] = r >= 100 && r < 132 ? -1 : e[(size_t) j];
    }
    // blobs: up [F][LT] then down [LT][F] MXFP4, 17 bytes a 32 values; bytes 0x70..0x7f keep codes and scales finite
    const size_t up_bytes = (size_t) F * (LT / 32) * 17, blob = up_bytes + (size_t) LT * (F / 32) * 17;
    std::vector<uint8_t> blobs((size_t) NE * blob);
    for (uint8_t& b : blobs) b = (uint8_t) (0x70 | (gen() & 15));
    uint8_t* d_blobs = dev(blobs);
    std::vector<unsigned long long> tab(NE);
    for (int e = 0; e < NE; ++e) tab[(size_t) e] = reinterpret_cast<unsigned long long>(d_blobs) + (unsigned long long) e * blob;
    unsigned long long* d_tab = dev(tab);
    const auto lat = rnd((size_t) rows * LT, -2.f, 2.f, 78);
    float* d_lat = dev(lat);
    int32_t* d_ids = dev(ids);
    // the planes: at once, and in two calls into larger planes
    void* d_q1 = zeros<uint8_t>(mxp::act_bytes(rows, LT));
    void* d_q2 = zeros<uint8_t>(mxp::act_bytes(act_rows, LT));
    mxp::quantize_tokens(d_lat, rows, LT, LT, d_q1, nullptr);
    mxp::quantize_tokens_at(d_lat, 150, LT, LT, d_q2, act_rows, 0, nullptr);
    mxp::quantize_tokens_at(d_lat + (size_t) 150 * LT, rows - 150, LT, LT, d_q2, act_rows, 150, nullptr);
    {
        const auto a = host((uint8_t*) d_q1, mxp::act_bytes(rows, LT)), b = host((uint8_t*) d_q2, mxp::act_bytes(act_rows, LT));
        const size_t s1 = mxp::act_bytes(rows, LT) - (size_t) rows * (LT / 32);
        const size_t s2 = mxp::act_bytes(act_rows, LT) - (size_t) act_rows * (LT / 32);
        const bool ok = std::memcmp(a.data(), b.data(), (size_t) rows * LT) == 0 &&
                        std::memcmp(a.data() + s1, b.data() + s2, (size_t) rows * (LT / 32)) == 0;
        expect(ok, "quantize_tokens_at (two calls) against quantize_tokens");
    }
    int32_t *d_bounds = zeros<int32_t>(NE + 1), *d_tok = zeros<int32_t>(P), *d_dst = zeros<int32_t>(P), *d_exp = zeros<int32_t>(P);
    int32_t *d_lb = zeros<int32_t>(NE + 1), *d_blk = zeros<int32_t>(NE + 1);
    void* d_sort = zeros<uint8_t>(bk::moe_sort_scratch(P, NE));
    float* d_h = zeros<float>((size_t) P * F);
    void* d_hq = zeros<uint8_t>(mxp::act_bytes(P, F));
    float *d_ref = zeros<float>((size_t) P * LT), *d_got = zeros<float>((size_t) P * LT);
    bk::moe_sort(d_ids, rows, k, NE, d_sort, d_bounds, d_tok, d_dst, d_exp, nullptr);
    // pairs [q0, q0 + n) from planes `act` of `ar` rows into out
    const auto piece = [&](int q0, int n, const void* act, int64_t ar, float* out) {
        clip_bounds(d_bounds, NE, q0, n, d_lb, nullptr);
        mxp::plan_blocks(d_lb, NE, d_blk, nullptr);
        mxp::Product up;
        up.blobs = d_tab;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = NE;
        up.act = act;
        up.act_rows = ar;
        up.bounds = d_lb;
        up.blk_off = d_blk;
        up.blocks = mxp::max_blocks(n, NE);
        up.ids = d_tok + q0;
        up.dst = d_h;
        up.ld_dst = F;
        up.w_mxfp4 = true;
        mxp::run(up, nullptr);
        relu2_routed_range(d_h, F, d_lb, d_lb + NE, n, 15.f, nullptr);
        mxp::quantize_range(d_h, F, F, d_hq, n, d_lb, d_lb + NE, n, nullptr);
        mxp::Product dn = up;
        dn.w_off = up_bytes;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.act = d_hq;
        dn.act_rows = n;
        dn.ids = nullptr;
        dn.dst_ids = d_dst + q0;
        dn.dst = out;
        dn.ld_dst = LT;
        mxp::run(dn, nullptr);
    };
    piece(0, P, d_q1, rows, d_ref);
    for (int q0 = 0; q0 < P; q0 += Q) piece(q0, std::min(Q, P - q0), d_q2, act_rows, d_got);
    cudaDeviceSynchronize();
    const auto ref = host(d_ref, (size_t) P * LT), got = host(d_got, (size_t) P * LT);
    bool finite = true, some = false;
    for (float v : ref) finite = finite && std::isfinite(v), some = some || v != 0.f;
    expect(finite && some, "moe runs: the reference pairs are finite and not all zero");
    expect(std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0, "moe runs: pairs by pieces against at once (bitwise)");
    for (void* p : {(void*) d_blobs, (void*) d_tab, (void*) d_lat, (void*) d_ids, d_q1, d_q2, (void*) d_bounds, (void*) d_tok,
                    (void*) d_dst, (void*) d_exp, (void*) d_lb, (void*) d_blk, d_sort, (void*) d_h, d_hq, (void*) d_ref,
                    (void*) d_got})
        cudaFree(p);
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        test_residual();
        test_gdp();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_vision();
        test_moe_stage();
        test_moe_stage_graph();
        test_moe_runs();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_kernels_parity: %d failed\n" : "mistral5_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
