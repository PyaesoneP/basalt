// tests/models/qwen4exp/kernels/kv_q8_parity.cpp - INT8 KV append/gather against a host reference (GPU, no model).
//
// Appends random K/V cells at scattered positions through a non-identity page table into both the INT8 pools
// (kv_append_q8_step) and the FP16 pools (kv_append_step), gathers random cell sets from both, and checks:
//   1. INT8 codes and FP16 scales are BITWISE equal to the host reference (same f16_from_f32 rounding);
//   2. the INT8 gather is BITWISE equal to the host dequantization of those codes;
//   3. against the FP16 path, the INT8 values differ by at most half a quantization step of their group plus the
//      fp16 rounding of both sides (0.624 steps);
//   4. the prompt path's append stores the same bits as the decode appends, INT8 and FP16;
//   5. with values past fp16's range, infinite or NaN, both paths still store the host reference's bits, and every
//      INT8 scale and every value gathered from INT8 is finite.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) { T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc"); ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset"); return p; }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }

constexpr float kHalfMax = 65504.0f;
float held(float x) { return std::fabs(x) > kHalfMax ? std::copysign(kHalfMax, x) : x; }   // a NaN stays one
// one 64-value group as the appends store it
uint16_t host_group(const float* x, int8_t* codes) {
    float amax = 0.f;
    for (int t = 0; t < 64; ++t) amax = std::fmax(amax, std::fabs(held(x[t])));
    const uint16_t sb = k::f16_from_f32(amax / 127.0f);
    const float sf = k::f32_from_f16(sb);
    const int cap = sf > 0.f ? (int) std::fmin(127.0f, std::floor(kHalfMax / sf)) : 0;
    for (int t = 0; t < 64; ++t)
        codes[t] = sf > 0.f && !std::isnan(x[t]) ? (int8_t) std::clamp((int) std::nearbyint(held(x[t]) / sf), -cap, cap) : 0;
    return sb;
}
}  // namespace

int main() {
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;                                                              // several pages in a small pool
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size, G = D / k::KV_Q8_GROUP;
    const int pages = 8, cells = pages * P;
    std::mt19937 rng(17);
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 5 + 3) % pages;            // a non-identity permutation
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "table");
    int8_t *kq = dalloc<int8_t>((size_t) cells * H * D), *vq = dalloc<int8_t>((size_t) cells * H * D);
    uint16_t *ks = dalloc<uint16_t>((size_t) cells * H * G), *vs = dalloc<uint16_t>((size_t) cells * H * G);
    uint16_t *kp = dalloc<uint16_t>((size_t) cells * H * D), *vp = dalloc<uint16_t>((size_t) cells * H * D);
    float *kcur = dalloc<float>(H * D), *vcur = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    std::vector<std::vector<float>> hk(cells), hv(cells);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);
    const int n_fill = cells - 37;                                                  // leave some cells empty
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        std::vector<float> kv(H * D), vv(H * D);
        const float scale = (n % 7 == 0) ? 1e-3f : (n % 11 == 0 ? 40.f : 1.f);    // small and large groups
        for (auto& x : kv) x = nd(rng) * scale;
        for (auto& x : vv) x = nd(rng) * scale;
        if (n % 13 == 0) std::fill(kv.begin(), kv.begin() + 64, 0.f);              // an all-zero group
        hk[pos] = kv; hv[pos] = vv;
        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
        ck(cudaMemcpy(kcur, kv.data(), kv.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vcur, vv.data(), vv.size() * 4, cudaMemcpyHostToDevice), "v");
        k::kv_append_q8_step(kq, vq, ks, vs, d_table, step, kcur, vcur, s, nullptr);
        k::kv_append_step(kp, vp, d_table, step, kcur, vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "append");
    }
    // 1. codes and scales bitwise vs the host reference
    std::vector<int8_t> hkq((size_t) cells * H * D), hvq(hkq.size());
    std::vector<uint16_t> hks((size_t) cells * H * G), hvs(hks.size());
    ck(cudaMemcpy(hkq.data(), kq, hkq.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hvq.data(), vq, hvq.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hks.data(), ks, hks.size() * 2, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hvs.data(), vs, hvs.size() * 2, cudaMemcpyDeviceToHost), "d2h");
    long bad_codes = 0;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        for (int kvsel = 0; kvsel < 2; ++kvsel)
            for (int h = 0; h < H; ++h)
                for (int g = 0; g < G; ++g) {
                    const float* x = (kvsel ? hv[pos] : hk[pos]).data() + h * D + g * 64;
                    float amax = 0.f;
                    for (int t = 0; t < 64; ++t) amax = std::fmax(amax, std::fabs(x[t]));
                    const uint16_t sb = k::f16_from_f32(amax / 127.0f);
                    const float sf = k::f32_from_f16(sb);
                    const long long row = ((long long) table[pos / P] * H + h) * P + pos % P;
                    if ((kvsel ? hvs : hks)[row * G + g] != sb) ++bad_codes;
                    for (int t = 0; t < 64; ++t) {
                        int q = sf > 0.f ? (int) std::nearbyint(x[t] / sf) : 0;
                        q = std::clamp(q, -127, 127);
                        if ((kvsel ? hvq : hkq)[row * D + g * 64 + t] != (int8_t) q) ++bad_codes;
                    }
                }
    }
    if (bad_codes) { std::fprintf(stderr, "FAIL: %ld codes/scales differ from the host reference\n", bad_codes); ++g_fail; }
    // 2 + 3. gather random selections from both paths
    const int max_ids = 200;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t *k8 = dalloc<uint16_t>((size_t) max_ids * H * D), *v8 = dalloc<uint16_t>((size_t) max_ids * H * D);
    uint16_t *k16 = dalloc<uint16_t>((size_t) max_ids * H * D), *v16 = dalloc<uint16_t>((size_t) max_ids * H * D);
    double worst = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        const int n_ids = 1 + (int) (rng() % max_ids);
        std::vector<int32_t> ids(n_ids);
        for (auto& id : ids) id = positions[rng() % n_fill];
        ck(cudaMemcpy(d_ids, ids.data(), n_ids * 4, cudaMemcpyHostToDevice), "ids");
        int32_t hstep[k::kStepCount] = {0, 0, 0, n_ids};
        ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
        k::kv_gather_q8_step(kq, vq, ks, vs, d_table, d_ids, step, max_ids, s, k8, v8, nullptr);
        k::kv_gather_step(kp, vp, d_table, d_ids, step, max_ids, s, k16, v16, nullptr);
        ck(cudaDeviceSynchronize(), "gather");
        std::vector<uint16_t> a8((size_t) n_ids * H * D), b8(a8.size()), a16(a8.size()), b16(a8.size());
        ck(cudaMemcpy(a8.data(), k8, a8.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b8.data(), v8, b8.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(a16.data(), k16, a16.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b16.data(), v16, b16.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        for (int j = 0; j < n_ids; ++j)
            for (int h = 0; h < H; ++h) {
                const long long row = ((long long) table[ids[j] / P] * H + h) * P + ids[j] % P;
                for (int d = 0; d < D; ++d) {
                    const size_t o = ((size_t) j * H + h) * D + d;
                    for (int kvsel = 0; kvsel < 2; ++kvsel) {
                        const float sf = k::f32_from_f16((kvsel ? hvs : hks)[row * G + d / 64]);
                        const int8_t q = (kvsel ? hvq : hkq)[row * D + d];
                        const uint16_t want = k::f16_from_f32((float) q * sf);
                        const uint16_t got = (kvsel ? b8 : a8)[o];
                        if (got != want) { if (g_fail < 5) std::fprintf(stderr, "FAIL: gather id %d h %d d %d\n", j, h, d); ++g_fail; }
                        const float ref = k::f32_from_f16((kvsel ? b16 : a16)[o]);
                        const double err = std::fabs(k::f32_from_f16(got) - ref) / (sf > 0 ? sf : 1.0);
                        worst = std::max(worst, err);
                    }
                }
            }
    }
    // |x - q*sf| <= sf/2 (the stored scale keeps |x|/sf <= 127.06, so no clamping), plus the fp16 rounding of each
    // side: at most 2^-11 relative of a value up to 127*sf, i.e. 127/2048 = 0.062 steps each -> 0.5 + 0.124
    if (!(worst <= 0.5 + 2.0 * 127.0 / 2048.0 + 1e-3)) { std::fprintf(stderr, "FAIL: INT8 vs FP16 error %.3f steps\n", worst); ++g_fail; }
    // 4. the prompt path's append, all cells in one call (a cell never appended holds zeros in both)
    {
        std::vector<float> K((size_t) cells * H * D, 0.f), V(K.size(), 0.f);
        for (int c = 0; c < cells; ++c) {
            std::copy(hk[c].begin(), hk[c].end(), K.begin() + (std::ptrdiff_t) c * H * D);
            std::copy(hv[c].begin(), hv[c].end(), V.begin() + (std::ptrdiff_t) c * H * D);
        }
        float *dK = dalloc<float>(K.size()), *dV = dalloc<float>(V.size());
        up(dK, K); up(dV, V);
        int8_t *pkq = dalloc<int8_t>(K.size()), *pvq = dalloc<int8_t>(K.size());
        uint16_t *pks = dalloc<uint16_t>((size_t) cells * H * G), *pvs = dalloc<uint16_t>((size_t) cells * H * G);
        uint16_t *pkp = dalloc<uint16_t>(K.size()), *pvp = dalloc<uint16_t>(K.size());
        basalt::prefill::kv_append(dK, dV, cells, 0, d_table, P, nullptr, nullptr, pkq, pvq, pks, pvs, nullptr);
        basalt::prefill::kv_append(dK, dV, cells, 0, d_table, P, pkp, pvp, nullptr, nullptr, nullptr, nullptr, nullptr);
        ck(cudaDeviceSynchronize(), "prompt append");
        const bool same = down(pkq, K.size()) == hkq && down(pvq, K.size()) == hvq && down(pks, hks.size()) == hks &&
                          down(pvs, hvs.size()) == hvs && down(pkp, K.size()) == down(kp, K.size()) &&
                          down(pvp, K.size()) == down(vp, K.size());
        if (!same) { std::fprintf(stderr, "FAIL: the prompt path's append stores other bits than the decode appends\n"); ++g_fail; }
        for (void* p : {(void*) dK, (void*) dV, (void*) pkq, (void*) pvq, (void*) pks, (void*) pvs, (void*) pkp, (void*) pvp}) ck(cudaFree(p), "free");
    }
    // 5. one extreme value in a group of ordinary ones, a group of nothing else, and both signs
    {
        const float extremes[] = {65504.f, 65519.f, 65520.f, 1e5f, 8.3e6f, 8.32e6f, 1e8f, 3e38f, INFINITY, NAN};
        const int n = (int) (sizeof extremes / sizeof extremes[0]);                    // one cell each
        std::vector<float> K((size_t) n * H * D), V(K.size());
        for (auto& x : K) x = nd(rng);
        for (auto& x : V) x = nd(rng);
        for (int c = 0; c < n; ++c)
            for (int h = 0; h < H; ++h) {
                float *kr = K.data() + ((size_t) c * H + h) * D, *vr = V.data() + ((size_t) c * H + h) * D;
                kr[5] = extremes[c];
                vr[64 + 40] = -extremes[c];
                std::fill(vr + 128, vr + 192, extremes[c]);
            }
        std::vector<int32_t> flat(pages);
        for (int i = 0; i < pages; ++i) flat[i] = i;
        int32_t *t1 = dalloc<int32_t>(pages), *ids1 = dalloc<int32_t>(n);
        up(t1, flat);
        std::vector<int32_t> cell(n);
        for (int c = 0; c < n; ++c) cell[c] = c;
        up(ids1, cell);
        const size_t nv = (size_t) P * H * D, ns = (size_t) P * H * G;                 // one page
        int8_t *q[2][2];
        uint16_t *sc[2][2], *fp[2][2];
        for (int w = 0; w < 2; ++w)
            for (int kvsel = 0; kvsel < 2; ++kvsel) {
                q[w][kvsel] = dalloc<int8_t>(nv);
                sc[w][kvsel] = dalloc<uint16_t>(ns);
                fp[w][kvsel] = dalloc<uint16_t>(nv);
            }
        for (int c = 0; c < n; ++c) {
            up(kcur, std::vector<float>(K.begin() + (std::ptrdiff_t) c * H * D, K.begin() + (std::ptrdiff_t) (c + 1) * H * D));
            up(vcur, std::vector<float>(V.begin() + (std::ptrdiff_t) c * H * D, V.begin() + (std::ptrdiff_t) (c + 1) * H * D));
            up(step, std::vector<int32_t>{c, c + 1, 0, 0});
            k::kv_append_q8_step(q[0][0], q[0][1], sc[0][0], sc[0][1], t1, step, kcur, vcur, s, nullptr);
            k::kv_append_step(fp[0][0], fp[0][1], t1, step, kcur, vcur, s, nullptr);
            ck(cudaDeviceSynchronize(), "extreme append");
        }
        float *dK = dalloc<float>(K.size()), *dV = dalloc<float>(V.size());
        up(dK, K); up(dV, V);
        basalt::prefill::kv_append(dK, dV, n, 0, t1, P, nullptr, nullptr, q[1][0], q[1][1], sc[1][0], sc[1][1], nullptr);
        basalt::prefill::kv_append(dK, dV, n, 0, t1, P, fp[1][0], fp[1][1], nullptr, nullptr, nullptr, nullptr, nullptr);
        uint16_t* g8[2] = {dalloc<uint16_t>((size_t) n * H * D), dalloc<uint16_t>((size_t) n * H * D)};
        up(step, std::vector<int32_t>{0, 0, 0, n});
        k::kv_gather_q8_step(q[0][0], q[0][1], sc[0][0], sc[0][1], t1, ids1, step, n, s, g8[0], g8[1], nullptr);
        ck(cudaDeviceSynchronize(), "extreme gather");
        long bad_bits = 0, bad_scale = 0, bad_read = 0;
        for (int kvsel = 0; kvsel < 2; ++kvsel) {
            const std::vector<float>& X = kvsel ? V : K;
            const auto read = down(g8[kvsel], (size_t) n * H * D);
            for (uint16_t b : read) bad_read += !std::isfinite(k::f32_from_f16(b));
            for (int w = 0; w < 2; ++w) {
                const auto hq = down(q[w][kvsel], nv);
                const auto hs = down(sc[w][kvsel], ns);
                const auto hf = down(fp[w][kvsel], nv);
                for (int c = 0; c < n; ++c)
                    for (int h = 0; h < H; ++h) {
                        const size_t row = (size_t) h * P + c, src = ((size_t) c * H + h) * D;
                        for (int g = 0; g < G; ++g) {
                            int8_t codes[64];
                            const uint16_t sb = host_group(X.data() + src + g * 64, codes);
                            bad_bits += hs[row * G + g] != sb || std::memcmp(codes, hq.data() + row * D + g * 64, 64) != 0;
                            bad_scale += !std::isfinite(k::f32_from_f16(hs[row * G + g]));
                        }
                        for (int d = 0; d < D; ++d) {
                            const float x = X[src + d], y = k::f32_from_f16(hf[row * D + d]);
                            bad_bits += std::isnan(x) ? !std::isnan(y) : hf[row * D + d] != k::f16_from_f32(held(x));
                        }
                    }
            }
        }
        if (bad_bits) { std::fprintf(stderr, "FAIL: %ld extreme groups or FP16 values differ from the host reference\n", bad_bits); ++g_fail; }
        if (bad_scale) { std::fprintf(stderr, "FAIL: %ld scales are not finite\n", bad_scale); ++g_fail; }
        if (bad_read) { std::fprintf(stderr, "FAIL: %ld gathered INT8 values are not finite\n", bad_read); ++g_fail; }
    }
    std::printf("kv_q8_parity: %s (worst INT8-vs-FP16 error %.3f quantization steps)\n", g_fail ? "FAILED" : "OK", worst);
    return g_fail ? 1 : 0;
}
