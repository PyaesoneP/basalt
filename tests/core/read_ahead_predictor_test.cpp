// The read-ahead predictor (core/read_ahead_predictor.hpp): the ridge solve against its equations, the file round trip
// and its refusals, the int8 rows against the solved ones, and the pick rule (the margin over each token's k-th, the
// skip, the order and the cap) against a plain float reference.
#include "basalt/core/read_ahead_predictor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%-64s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) ++fails;
}

// (A + lam * mean diag * I) W = C, residual relative to C
void ridge_case() {
    std::mt19937 rng(7);
    std::normal_distribution<double> nd;
    const int m = 70, nz = 9, T = 400;
    std::vector<double> X((size_t) T * m), A((size_t) m * m, 0.0), C((size_t) m * nz, 0.0), Y((size_t) T * nz);
    for (auto& v : X) v = nd(rng);
    for (auto& v : Y) v = nd(rng);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) A[(size_t) i * m + j] += X[(size_t) t * m + i] * X[(size_t) t * m + j];
            for (int z = 0; z < nz; ++z) C[(size_t) i * nz + z] += X[(size_t) t * m + i] * Y[(size_t) t * nz + z];
        }
    const std::vector<double> A0 = A;
    double tr = 0.0;
    for (int i = 0; i < m; ++i) tr += A0[(size_t) i * m + i];
    std::vector<double> W((size_t) m * nz);
    const bool ok = basalt::core::ridge_solve(A, C.data(), m, nz, 0.01, W.data());
    double worst = 0.0;
    for (int i = 0; i < m && ok; ++i)
        for (int z = 0; z < nz; ++z) {
            double r = 0.01 * tr / m * W[(size_t) i * nz + z];
            for (int j = 0; j < m; ++j) r += A0[(size_t) i * m + j] * W[(size_t) j * nz + z];
            worst = std::max(worst, std::fabs(r - C[(size_t) i * nz + z]) / (std::fabs(C[(size_t) i * nz + z]) + 1.0));
        }
    std::printf("ridge solve: worst relative residual %.2e\n", worst);
    check(ok && worst < 1e-9, "ridge_solve satisfies its equations");
    std::vector<double> bad((size_t) 4, 0.0);
    bad[0] = -1.0;
    std::vector<double> w4(2);
    const double c2[2] = {1.0, 1.0};
    check(!basalt::core::ridge_solve(bad, c2, 2, 1, 0.0, w4.data()), "ridge_solve refuses a matrix that is not positive definite");
}

// a predictor of 3 layers x 64 experts x 64 inputs, from a random W
basalt::core::ReadAheadPredictor make(std::vector<double>& Wd, int t) {
    basalt::core::ReadAheadPredictor p;
    const int N = 64, NE = 64;
    p.resize(3, N, NE, 4, 2);
    std::mt19937 rng(11);
    std::normal_distribution<double> nd;
    Wd.assign((size_t) (N + 1) * NE, 0.0);
    for (auto& v : Wd) v = nd(rng) * 0.3;
    p.set_layer(t, Wd.data());
    return p;
}

void file_case() {
    std::vector<double> W;
    basalt::core::ReadAheadPredictor p = make(W, 2);
    p.tokens = 12345;
    p.fingerprint = 0xabcdef;
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_read_ahead_test.pred").string();
    std::string err;
    check(basalt::core::save_read_ahead_predictor(path, p, err), "save");
    basalt::core::ReadAheadPredictor r;
    const bool ok = basalt::core::load_read_ahead_predictor(path, r, err);
    check(ok && r.q == p.q && r.s == p.s && r.b == p.b && r.tokens == 12345 && r.fingerprint == 0xabcdef &&
              r.n_layers == 3 && r.n_embd == 64 && r.n_expert == 64 && r.k == 4 && r.lead == 2,
          "load gives back what was saved");
    {   // one byte more: refused
        std::FILE* f = std::fopen(path.c_str(), "ab");
        std::fputc(0, f);
        std::fclose(f);
    }
    check(!basalt::core::load_read_ahead_predictor(path, r, err), "a file of the wrong length is refused");
    std::filesystem::remove(path);
    check(!basalt::core::load_read_ahead_predictor(path, r, err), "a missing file is refused");
    check(basalt::core::router_fingerprint((const int8_t*) "ab", 2) != basalt::core::router_fingerprint((const int8_t*) "ba", 2),
          "the fingerprint depends on the order of the codes");
}

void rows_case() {
    std::vector<double> W;
    const basalt::core::ReadAheadPredictor p = make(W, 2);
    const int N = 64, NE = 64;
    double worst = 0.0;
    for (int e = 0; e < NE; ++e)
        for (int i = 0; i < N; ++i) {
            const double q = p.q[((size_t) 2 * NE + e) * N + i] * (double) p.s[((size_t) 2 * NE + e) * (N / 32) + i / 32];
            const double amax_bound = 1.0 / 127.0;   // half a step of a block's scale, relative to its largest value
            double amax = 0.0;
            for (int j = i / 32 * 32; j < i / 32 * 32 + 32; ++j) amax = std::max(amax, std::fabs(W[(size_t) j * NE + e]));
            worst = std::max(worst, std::fabs(q - W[(size_t) i * NE + e]) / amax / amax_bound);
        }
    check(worst <= 0.5 + 1e-4, "int8 rows are within half a step of the solved ones");
    bool bias = true;
    for (int e = 0; e < NE; ++e) bias = bias && p.b[(size_t) 2 * NE + e] == (float) W[(size_t) N * NE + e];
    check(bias, "the bias is the solved row after the inputs");
}

// the pick rule against a float reference on the dequantized rows
void pick_case() {
    std::vector<double> W;
    const basalt::core::ReadAheadPredictor p = make(W, 2);
    const int N = 64, NE = 64, K = 4, T = 3;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) T * N);
    for (auto& v : x) v = nd(rng);
    // reference: the same quantization of x (per 32, amax / 127), then the margins
    std::vector<float> best(NE, -INFINITY);
    for (int t = 0; t < T; ++t) {
        std::vector<float> xq(N), z(NE);
        for (int b = 0; b < N / 32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[(size_t) t * N + b * 32 + i]));
            const float s = amax / 127.0f;
            for (int i = 0; i < 32; ++i) xq[b * 32 + i] = std::lrintf(x[(size_t) t * N + b * 32 + i] / s) * s;
        }
        for (int e = 0; e < NE; ++e) {
            double acc = p.b[(size_t) 2 * NE + e];
            for (int i = 0; i < N; ++i)
                acc += (double) xq[i] * p.q[((size_t) 2 * NE + e) * N + i] * p.s[((size_t) 2 * NE + e) * (N / 32) + i / 32];
            z[e] = (float) acc;
        }
        std::vector<float> s = z;
        std::sort(s.begin(), s.end(), std::greater<float>());
        for (int e = 0; e < NE; ++e) best[e] = std::max(best[e], z[e] - s[K - 1]);
    }
    auto skip = [](int e) { return e % 5 == 0; };
    std::vector<int> want;
    for (int e = 0; e < NE; ++e)
        if (best[e] >= basalt::core::kReadAheadMargin && !skip(e)) want.push_back(e);
    std::sort(want.begin(), want.end(), [&](int a, int b) { return best[a] > best[b]; });
    int32_t out[basalt::core::kReadAheadMost];
    const int n = p.pick(2, x.data(), T, skip, out, basalt::core::kReadAheadMost);
    bool same = n == (int) std::min<size_t>(want.size(), basalt::core::kReadAheadMost);
    for (int i = 0; same && i < n; ++i) same = out[i] == want[(size_t) i];
    std::printf("pick: %d experts over a margin of %.2f (reference %zu)\n", n, basalt::core::kReadAheadMargin, want.size());
    check(same && n > 0, "pick takes the experts over the margin, most likely first, skipping");
    const int n2 = p.pick(2, x.data(), T, skip, out, 2);
    check(n2 == std::min(2, (int) want.size()) && (n2 < 1 || out[0] == want[0]) && (n2 < 2 || out[1] == want[1]),
          "pick keeps the most likely when capped");
    check(p.pick(1, x.data(), T, skip, out, 8) == 0 && p.pick(3, x.data(), T, skip, out, 8) == 0,
          "no pick for a layer below the lead or past the last");
}

// the pick on given logits (the approximate pass's): each token's lead over its own k-th, the best token per expert,
// a margin below zero taking experts just under the k-th, the skip and the cap
void logits_pick_case() {
    const int NE = 8, K = 2;
    //                     e:  0     1     2     3     4     5     6     7
    const float z[2 * NE] = {5.0f, 4.0f, 3.9f, 1.0f, 0.0f, 0.0f, 0.0f, 3.0f,    // token 0: k-th 4.0
                             0.0f, 0.0f, 0.0f, 2.0f, 6.0f, 1.5f, 0.0f, 0.0f};   // token 1: k-th 2.0
    auto none = [](int) { return false; };
    int32_t out[8];
    // leads: e0 +1.0, e4 +4.0, e1 0, e3 0, e2 -0.1, e5 -0.5, e7 -1.0
    int n = basalt::core::read_ahead_pick(z, 2, NE, K, 0.1f, none, out, 8);
    check(n == 2 && out[0] == 4 && out[1] == 0, "logits pick: over the margin, the largest lead first");
    n = basalt::core::read_ahead_pick(z, 2, NE, K, -0.5f, none, out, 8);
    bool ok = n == 6 && out[0] == 4 && out[1] == 0 && out[4] == 2 && out[5] == 5;
    check(ok, "logits pick: a margin below zero takes the experts just under the k-th");
    n = basalt::core::read_ahead_pick(z, 2, NE, K, -0.5f, [](int e) { return e == 0; }, out, 3);
    check(n == 3 && out[0] == 4 && out[1] != 0 && out[2] != 0, "logits pick: skipped experts are left out, capped");
    check(basalt::core::read_ahead_pick(z, 2, NE, 0, 0.1f, none, out, 8) == 0, "logits pick: no pick without a k");
}

}  // namespace

int main() {
    ridge_case();
    file_case();
    rows_case();
    pick_case();
    logits_pick_case();
    std::printf("%s\n", fails == 0 ? "read_ahead_predictor_test: all passed" : "read_ahead_predictor_test: FAILED");
    return fails == 0 ? 0 : 1;
}
