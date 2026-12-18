// tests/kernels/cpu/mxfp4_mx8_test.cpp - mxfp4_mx8.hpp at Mistral 5 Nano's expert shapes (up [4096 x 768], down
// [768 x 4096]):
//   - mxfp8_round_rows bitwise against a scalar reference of the reference's rule (the block scale from
//     amax * fl(1 / 448) rounded up, a subnormal ratio only above 2^-127, a zero scale giving zeros; the E4M3 code found
//     on the exact grid, ties to even), over random rows with blocks spanning many binades, zeros, a block whose amax is
//     exactly 448 x 2^k, and tiny blocks on both sides of the zero scale;
//   - the same values as the GPU prompt path's MXFP8 planes (prefill::mxfp8::quantize_tokens), decoded;
//   - mxfp4_f32_rows against an FP64 dot over the decoded E2M1 weights, and a token's result the same bits at every nt;
//   - a microbench line: one thread, one expert's up and down rows, for 1 and 16 tokens.
#include "basalt/kernels/cpu/mxfp4_mx8.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace mx = basalt::prefill::mxfp8;

namespace {

int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

// E4M3 (fn) code -> value; NaN for the two NaN codes.
double e4m3_value(int c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return s ? -v : v;
}

// The nearest E4M3 value to v (|v| <= 448), ties to the even code.
double e4m3_round(double v) {
    double best = 0, bd = INFINITY;
    int bc = 0;
    for (int c = 0; c < 256; ++c) {
        const double q = e4m3_value(c);
        if (std::isnan(q)) continue;
        const double d = std::fabs(q - v);
        if (d < bd || (d == bd && (c & 1) == 0 && (bc & 1) == 1)) best = q, bd = d, bc = c;
    }
    return best;
}

// The reference rule, scalar, from its description: the UE8M0 scale s = 127 + ceil(log2(ratio)) for a normal
// ratio = amax * fl(1 / 448) (at most 254), 1 for a subnormal ratio above 2^-127, 0 below (and for amax 0); 1 / scale
// is 0 at s = 0, so the block becomes zeros.
void ref_round(const float* x, float* y, int64_t n) {
    for (int64_t b = 0; b < n; b += 32) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const float ratio = amax * (1.0f / 448.0f);
        int s = 0;
        if (ratio >= std::ldexp(1.0f, -126)) {
            int ex;
            const float fr = std::frexp(ratio, &ex);   // ratio = fr * 2^ex, fr in [0.5, 1)
            s = std::min(254, 127 + (fr == 0.5f ? ex - 1 : ex));   // 127 + ceil(log2(ratio))
        } else if (ratio > std::ldexp(1.0f, -127)) {
            s = 1;
        }
        for (int i = 0; i < 32; ++i) {
            if (s == 0) { y[b + i] = std::copysign(0.0f, x[b + i]); continue; }
            const double v = std::min(448.0, std::max(-448.0, std::ldexp((double) x[b + i], 127 - s)));
            y[b + i] = std::copysign((float) std::ldexp(e4m3_round(v), s - 127), x[b + i]);
        }
    }
}

std::vector<float> random_rows(int rows, int cols, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> binade(-12, 6);
    std::vector<float> x((size_t) rows * cols);
    for (size_t b = 0; b < x.size(); b += 32) {
        const float s = std::ldexp(1.0f, binade(rng));
        for (int i = 0; i < 32; ++i) x[b + i] = nd(rng) * s * std::ldexp(1.0f, binade(rng) / 3);
    }
    // edge blocks: zeros, amax exactly 448 x 2^k, a single value, and tiny blocks: amax exactly 448 x 2^-127 (the
    // ratio 2^-127 or a step from it: the zero scale or 1), 2^-118 (a subnormal ratio above 2^-127: scale 1), 2^-121
    // (below: zeros), 448 x 2^-126 (the smallest normal ratio)
    for (int i = 0; i < 32; ++i) x[i] = 0.f;
    for (int i = 0; i < 32; ++i) x[32 + i] = (i == 5 ? 448.0f * 0.25f : nd(rng) * 0.01f);
    for (int i = 0; i < 32; ++i) x[64 + i] = i == 31 ? -3.0f : 0.f;
    const float tiny[4] = {std::ldexp(448.0f, -127), std::ldexp(1.0f, -118), std::ldexp(1.0f, -121), std::ldexp(448.0f, -126)};
    for (int k = 0; k < 4; ++k) {
        float* blk = x.data() + 96 + 32 * k;
        for (int i = 0; i < 32; ++i) blk[i] = tiny[k] * std::max(-1.0f, std::min(1.0f, nd(rng) * 0.4f));
        blk[7] = -tiny[k];
    }
    return x;
}

void test_round() {
    std::mt19937 rng(5);
    const int rows = 64, cols = 768;
    const std::vector<float> x = random_rows(rows, cols, rng);
    std::vector<float> got(x.size()), ref(x.size());
    cpu::mxfp8_round_rows(x.data(), got.data(), (int64_t) x.size());
    ref_round(x.data(), ref.data(), (int64_t) x.size());
    int64_t diff = 0;
    for (size_t i = 0; i < x.size(); ++i)
        if (std::memcmp(&got[i], &ref[i], 4) != 0 && ++diff <= 8)
            std::printf("  value %zu (block %zu): x %.9g got %.9g rule %.9g\n", i, i / 32, x[i], got[i], ref[i]);
    expect(diff == 0, "mxfp8_round_rows against the scalar rule");

    // the GPU prompt path's planes, decoded
    int64_t gdiff = -1;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        float* dx;
        void* dact;
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dact, mx::act_bytes(rows, cols));
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        mx::quantize_tokens(dx, rows, cols, cols, dact, nullptr);
        std::vector<uint8_t> planes(mx::act_bytes(rows, cols));
        cudaMemcpy(planes.data(), dact, planes.size(), cudaMemcpyDeviceToHost);
        const uint8_t* codes = planes.data();
        const uint8_t* scales = planes.data() + (size_t) rows * cols;
        gdiff = 0;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                const int sb = scales[(size_t) r * (cols / 32) + c / 32];
                const float v = (float) std::ldexp(e4m3_value(codes[(size_t) r * cols + c]), sb - 127);
                gdiff += std::memcmp(&v, &got[(size_t) r * cols + c], 4) != 0 && !(v == 0 && got[(size_t) r * cols + c] == 0);
            }
        cudaFree(dx);
        cudaFree(dact);
    }
    expect(gdiff <= 0, "mxfp8_round_rows against the GPU planes");
    std::printf("mxfp8_round_rows: %lld of %zu values differ from the scalar rule, %lld from the GPU planes%s\n",
                (long long) diff, x.size(), (long long) gdiff, gdiff < 0 ? " (no GPU)" : "");
}

// A random MXFP4 matrix [rows][k] (block_mxfp4 rows) and its values.
void random_mxfp4(int rows, int k, std::mt19937& rng, std::vector<uint8_t>& w, std::vector<double>& val) {
    static const double kv[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    std::uniform_int_distribution<int> code(0, 15), sc(127 - 9, 127 - 4);
    const size_t row_bytes = (size_t) k / 32 * 17;
    w.assign((size_t) rows * row_bytes, 0);
    val.assign((size_t) rows * k, 0);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < k / 32; ++b) {
            uint8_t* blk = w.data() + (size_t) r * row_bytes + (size_t) b * 17;
            blk[0] = (uint8_t) sc(rng);
            const double s = std::ldexp(1.0, blk[0] - 127);
            for (int j = 0; j < 16; ++j) {
                const int lo = code(rng), hi = code(rng);
                blk[1 + j] = (uint8_t) (lo | (hi << 4));
                val[(size_t) r * k + b * 32 + j] = (lo & 8 ? -1 : 1) * kv[lo & 7] * s;
                val[(size_t) r * k + b * 32 + 16 + j] = (hi & 8 ? -1 : 1) * kv[hi & 7] * s;
            }
        }
}

void test_rows(int rows, int k, const char* name) {
    std::mt19937 rng(rows + k);
    std::vector<uint8_t> w;
    std::vector<double> val;
    random_mxfp4(rows, k, rng, w, val);
    const size_t row_bytes = (size_t) k / 32 * 17;
    const int NT = 21;
    std::vector<float> a = random_rows(NT, k, rng);
    cpu::mxfp8_round_rows(a.data(), a.data(), (int64_t) a.size());
    std::vector<const float*> ap(NT);
    std::vector<float> out((size_t) NT * rows);
    std::vector<float*> op(NT);
    for (int t = 0; t < NT; ++t) ap[t] = a.data() + (size_t) t * k, op[t] = out.data() + (size_t) t * rows;
    cpu::mxfp4_f32_rows(w.data(), row_bytes, k, ap.data(), NT, op.data(), 0, rows);

    double worst = 0;
    for (int t = 0; t < NT; ++t)
        for (int r = 0; r < rows; ++r) {
            double ref = 0, mag = 0;
            for (int c = 0; c < k; ++c) {
                ref += val[(size_t) r * k + c] * a[(size_t) t * k + c];
                mag += std::fabs(val[(size_t) r * k + c] * a[(size_t) t * k + c]);
            }
            worst = std::max(worst, std::fabs(out[(size_t) t * rows + r] - ref) / (mag + 1e-30));
        }
    expect(worst < 1e-6, "mxfp4_f32_rows against FP64");

    bool same = true;   // each token alone, and the rows split in two calls
    std::vector<float> one(rows);
    for (int t = 0; t < NT; ++t) {
        float* o = one.data();
        cpu::mxfp4_f32_rows(w.data(), row_bytes, k, &ap[t], 1, &o, 0, rows / 2);
        cpu::mxfp4_f32_rows(w.data(), row_bytes, k, &ap[t], 1, &o, rows / 2, rows);
        same &= !std::memcmp(one.data(), op[t], (size_t) rows * 4);
    }
    expect(same, "mxfp4_f32_rows token independence");
    std::printf("mxfp4_f32_rows %s: worst %.2e of FP64 (relative to sum |w a|), a token alone the same bits %s\n", name,
                worst, same ? "ok" : "NO");

    // the bench on hidden-state-like rows: the edge blocks above make subnormal products, each a microcode assist
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& v : a) v = nd(rng);
    cpu::mxfp8_round_rows(a.data(), a.data(), (int64_t) a.size());
    for (int nt : {1, 4, 16}) {
        const int iters = nt == 1 ? 200 : 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) cpu::mxfp4_f32_rows(w.data(), row_bytes, k, ap.data(), nt, op.data(), 0, rows);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("bench mxfp4_f32_rows %s %2d token(s), one thread: %.1f us, %.2f GB/s of weights, %.1f GFLOP/s\n", name,
                    nt, us, (double) w.size() / us / 1e3, 2.0 * rows * k * nt / us / 1e3);
    }
}

}  // namespace

int main() {
    test_round();
    test_rows(4096, 768, "up [4096 x 768]");
    test_rows(768, 4096, "down [768 x 4096]");
    if (g_fail) {
        std::printf("mxfp4_mx8_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("mxfp4_mx8_test: ok\n");
    return 0;
}
