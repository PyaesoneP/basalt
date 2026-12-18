// tests/kernels/router_plan_parity.cpp - router.hpp and expert_plan.hpp at Mistral 5 Nano's geometry (512 experts over
// 3,072 values, top 10, sigmoid scores with a selection bias, weights scaled by 3.16):
//   - router_bf16 / router: the logits against an FP64 host dot, the choice against the host's top-k of the biased scores
//     (rows whose k-th and (k+1)-th biased scores are within the logits' error are not compared), the weights against
//     the host's normalised unbiased scores;
//   - every row's logits, ids and weights bitwise the same alone and in windows of 4, 16 and 64 rows;
//   - moe_plan: each pair whose expert has a blob in exactly one group, under that blob, its group's entries in row
//     order, and no pair whose expert has none;
//   - moe_sort: the host's stable sort by expert (bounds, tok, dst, exp), the same at every window width;
//   - a microbench line each.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr int kE = 512, kD = 3072, kK = 10, kMaxT = 64;
constexpr float kScale = 3.16f;

#define CK(x)                                                                                     \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

uint16_t to_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

template <typename T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <typename T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

struct RouterOut {
    std::vector<float> logits, w;
    std::vector<int32_t> ids;
};

// One router call over rows [r0, r0 + n) of x.
RouterOut run_router(bool bf16, const float* d_x, const void* d_gate, const float* d_bias, int r0, int n,
                     const bk::RouterArgs& a) {
    float* d_logits;
    int32_t* d_ids;
    float* d_w;
    CK(cudaMalloc(&d_logits, (size_t) n * kE * 4));
    CK(cudaMalloc(&d_ids, (size_t) n * kK * 4));
    CK(cudaMalloc(&d_w, (size_t) n * kK * 4));
    const float* x = d_x + (size_t) r0 * kD;
    if (bf16)
        bk::router_bf16(x, (const uint16_t*) d_gate, d_bias, n, a, d_logits, d_ids, d_w, nullptr);
    else
        bk::router(x, (const float*) d_gate, d_bias, n, a, d_logits, d_ids, d_w, nullptr);
    CK(cudaDeviceSynchronize());
    RouterOut o{host(d_logits, (size_t) n * kE), host(d_w, (size_t) n * kK), host(d_ids, (size_t) n * kK)};
    cudaFree(d_logits);
    cudaFree(d_ids);
    cudaFree(d_w);
    return o;
}

void test_router(bool bf16) {
    const char* name = bf16 ? "router_bf16" : "router";
    std::mt19937 rng(bf16 ? 7 : 8);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kMaxT * kD), gate((size_t) kE * kD), bias(kE);
    for (float& v : x) v = nd(rng);
    for (float& v : gate) v = from_bf16(to_bf16(nd(rng) * 0.02f));   // BF16-exact, so both forms hold the same values
    for (float& v : bias) v = nd(rng) * 0.05f;
    std::vector<uint16_t> gate16(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) gate16[i] = to_bf16(gate[i]);

    float* d_x = dev(x);
    void* d_gate = bf16 ? (void*) dev(gate16) : (void*) dev(gate);
    float* d_bias = dev(bias);
    bk::RouterArgs a;
    a.n_expert = kE;
    a.n_embd = kD;
    a.k = kK;
    a.weight_scale = kScale;
    a.gate = bk::RouterGate::Sigmoid;

    const RouterOut full = run_router(bf16, d_x, d_gate, d_bias, 0, kMaxT, a);

    // FP64 reference.
    double worst_logit = 0, worst_w = 0;
    int compared = 0, near_ties = 0;
    for (int t = 0; t < kMaxT; ++t) {
        std::vector<double> lg(kE), s(kE), b(kE);
        for (int e = 0; e < kE; ++e) {
            double acc = 0;
            for (int c = 0; c < kD; ++c) acc += (double) gate[(size_t) e * kD + c] * x[(size_t) t * kD + c];
            lg[e] = acc;
            s[e] = 1.0 / (1.0 + std::exp(-acc));
            b[e] = s[e] + bias[e];
            const double err = std::fabs(full.logits[(size_t) t * kE + e] - acc) / (std::fabs(acc) + 0.05);   // floor: a twentieth of a typical logit
            worst_logit = std::max(worst_logit, err);
        }
        std::vector<int> order(kE);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return b[i] > b[j]; });
        if (b[order[kK - 1]] - b[order[kK]] < 1e-5) {
            ++near_ties;
            continue;
        }
        ++compared;
        double sum = 0;
        for (int r = 0; r < kK; ++r) sum += s[order[r]];
        for (int r = 0; r < kK; ++r) {
            expect(full.ids[(size_t) t * kK + r] == order[r], "router choice");
            const double ref = s[order[r]] / sum * kScale;
            worst_w = std::max(worst_w, std::fabs(full.w[(size_t) t * kK + r] - ref) / ref);
        }
    }
    expect(worst_logit < 1e-4, "router logits");
    expect(worst_w < 1e-5, "router weights");

    // A row's bits the same alone and in every window.
    bool same = true;
    for (int width : {1, 4, 16}) {
        for (int r0 = 0; r0 < kMaxT; r0 += width) {
            const RouterOut part = run_router(bf16, d_x, d_gate, d_bias, r0, width, a);
            same &= !std::memcmp(part.logits.data(), full.logits.data() + (size_t) r0 * kE, part.logits.size() * 4);
            same &= !std::memcmp(part.ids.data(), full.ids.data() + (size_t) r0 * kK, part.ids.size() * 4);
            same &= !std::memcmp(part.w.data(), full.w.data() + (size_t) r0 * kK, part.w.size() * 4);
        }
    }
    expect(same, "router row independence");
    std::printf("%s: logits worst %.2e of FP64, weights worst %.2e, %d rows compared (%d near ties skipped), a row "
                "alone the same bits %s\n",
                name, worst_logit, worst_w, compared, near_ties, same ? "ok" : "NO");

    // Microbench.
    float* d_logits;
    int32_t* d_ids;
    float* d_w;
    CK(cudaMalloc(&d_logits, (size_t) kMaxT * kE * 4));
    CK(cudaMalloc(&d_ids, (size_t) kMaxT * kK * 4));
    CK(cudaMalloc(&d_w, (size_t) kMaxT * kK * 4));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    for (int T : {1, 16}) {
        const int iters = 200;
        for (int i = 0; i < 10; ++i)
            bf16 ? bk::router_bf16(d_x, (const uint16_t*) d_gate, d_bias, T, a, d_logits, d_ids, d_w, st)
                 : bk::router(d_x, (const float*) d_gate, d_bias, T, a, d_logits, d_ids, d_w, st);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0, st);
        for (int i = 0; i < iters; ++i)
            bf16 ? bk::router_bf16(d_x, (const uint16_t*) d_gate, d_bias, T, a, d_logits, d_ids, d_w, st)
                 : bk::router(d_x, (const float*) d_gate, d_bias, T, a, d_logits, d_ids, d_w, st);
        cudaEventRecord(e1, st);
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = ms * 1e3 / iters;
        const double bytes = (double) kE * kD * (bf16 ? 2 : 4);
        std::printf("bench %s %2d row(s): %.1f us, %.0f GB/s of gate weights\n", name, T, us, bytes / us / 1e3);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    cudaStreamDestroy(st);
    cudaFree(d_logits);
    cudaFree(d_ids);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_gate);
    cudaFree(d_bias);
}

void test_plan() {
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> pick(0, kE - 1);
    std::vector<unsigned long long> blobs(kE);
    for (int e = 0; e < kE; ++e) blobs[e] = (e % 3 == 0) ? 0ull : 0x100000ull + (unsigned long long) e * 4096ull;
    unsigned long long* d_blobs = dev(blobs);

    bool plan_ok = true, sort_ok = true;
    for (int rows : {1, 4, 16, 64}) {
        // distinct experts per row, as the router chooses; some rows crowd a few experts
        std::vector<int32_t> ids((size_t) rows * kK);
        for (int r = 0; r < rows; ++r) {
            std::vector<int> seen;
            for (int j = 0; j < kK; ++j) {
                int e;
                do e = (r % 2) ? pick(rng) % 24 : pick(rng);
                while (std::find(seen.begin(), seen.end(), e) != seen.end());
                seen.push_back(e);
                ids[(size_t) r * kK + j] = e;
            }
        }
        const int n = rows * kK;
        int32_t* d_ids = dev(ids);
        unsigned long long* d_ptr;
        int32_t *d_start, *d_ng, *d_dst, *d_tok;
        CK(cudaMalloc(&d_ptr, n * 8));
        CK(cudaMalloc(&d_start, (n + 2) * 4));
        CK(cudaMalloc(&d_ng, 4));
        CK(cudaMalloc(&d_dst, n * 4));
        CK(cudaMalloc(&d_tok, n * 4));
        bk::moe_plan(d_ids, rows, kK, kE, d_blobs, d_ptr, d_start, d_ng, d_dst, d_tok, nullptr);
        CK(cudaDeviceSynchronize());
        const int ng = host(d_ng, 1)[0];
        const auto ptr = host(d_ptr, n);
        const auto dsts = host(d_dst, n), toks = host(d_tok, n);
        const auto start = host(d_start, n + 2);
        std::vector<int> hits(n, 0);
        for (int g = 0; g < ng; ++g) {
            for (int i = start[g]; i < start[g + 1]; ++i) {
                const int p = dsts[i];
                plan_ok &= p >= 0 && p < n && toks[i] == p / kK && blobs[ids[p]] == ptr[g] && ptr[g] != 0;
                if (i > start[g]) plan_ok &= dsts[i] > dsts[i - 1];
                if (p >= 0 && p < n) ++hits[p];
            }
        }
        for (int p = 0; p < n; ++p) plan_ok &= hits[p] == (blobs[ids[p]] ? 1 : 0);

        // moe_sort against the host's stable sort
        void* d_scr;
        int32_t *d_bounds, *d_stok, *d_sdst, *d_sexp;
        CK(cudaMalloc(&d_scr, std::max<size_t>(bk::moe_sort_scratch(n, kE), 4)));
        CK(cudaMalloc(&d_bounds, (kE + 1) * 4));
        CK(cudaMalloc(&d_stok, n * 4));
        CK(cudaMalloc(&d_sdst, n * 4));
        CK(cudaMalloc(&d_sexp, n * 4));
        bk::moe_sort(d_ids, rows, kK, kE, d_scr, d_bounds, d_stok, d_sdst, d_sexp, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return ids[i] < ids[j]; });
        const auto bounds = host(d_bounds, kE + 1), stok = host(d_stok, n), sdst = host(d_sdst, n), sexp = host(d_sexp, n);
        for (int e = 0, at = 0; e <= kE; ++e) {
            sort_ok &= bounds[e] == at;
            if (e < kE) at += (int) std::count(ids.begin(), ids.end(), e);
        }
        for (int i = 0; i < n; ++i)
            sort_ok &= sdst[i] == order[i] && stok[i] == order[i] / kK && sexp[i] == ids[order[i]];

        if (rows == 16) {
            const int iters = 500;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int i = 0; i < iters; ++i)
                bk::moe_plan(d_ids, rows, kK, kE, d_blobs, d_ptr, d_start, d_ng, d_dst, d_tok, nullptr);
            cudaEventRecord(e1);
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("bench moe_plan 16 rows x 10: %.1f us\n", ms * 1e3 / iters);
            cudaEventRecord(e0);
            for (int i = 0; i < iters; ++i)
                bk::moe_sort(d_ids, rows, kK, kE, d_scr, d_bounds, d_stok, d_sdst, d_sexp, nullptr);
            cudaEventRecord(e1);
            CK(cudaEventSynchronize(e1));
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("bench moe_sort 16 rows x 10: %.1f us\n", ms * 1e3 / iters);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        for (void* p : {(void*) d_ids, (void*) d_ptr, (void*) d_start, (void*) d_ng, (void*) d_dst, (void*) d_tok,
                        d_scr, (void*) d_bounds, (void*) d_stok, (void*) d_sdst, (void*) d_sexp})
            cudaFree(p);
    }
    expect(plan_ok, "moe_plan groups");
    expect(sort_ok, "moe_sort order");
    std::printf("moe_plan: every pair on the card once, in row order: %s; moe_sort: the host's stable sort: %s\n",
                plan_ok ? "ok" : "NO", sort_ok ? "ok" : "NO");
    cudaFree(d_blobs);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("router_plan_parity: no CUDA device, skipped\n");
        return 77;
    }
    test_router(true);
    test_router(false);
    test_plan();
    if (g_fail) {
        std::printf("router_plan_parity: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("router_plan_parity: ok\n");
    return 0;
}
