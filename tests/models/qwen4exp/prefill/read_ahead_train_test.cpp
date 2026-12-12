// --read-ahead-train's device sums and solve (prefill/read_ahead_train.hpp) against the same ridge regression summed
// on the host in double: random BF16 inputs and FP32 logits that are a linear map of the inputs two layers before
// plus noise, for a few layers: chunks in the prompt path's order (each chunk through every layer), one chunk of more
// rows than the trainer keeps (left out), and two groups of chunks in layer-major order (each layer through every chunk
// of the group), all taken by the device in pieces smaller than a chunk.
// The written predictor's int8 rows are compared with the reference's solved rows.  Exit 77 without a GPU.
#include "basalt/core/read_ahead_predictor.hpp"
#include "basalt/models/qwen4exp/prefill/read_ahead_train.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int L = 5, N = 64, NE = 32, LEAD = 2, K = 4;
constexpr int64_t ROWS = 48;

uint16_t bf16(float f) {   // round to nearest even, as the prompt path's conversion
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
        std::printf("read_ahead_train_test: no GPU, skipped\n");
        return 77;
    }
    std::string err;
    basalt::prefill::ReadAheadTrainer* tr = basalt::prefill::ReadAheadTrainer::start(L, N, NE, LEAD, ROWS, err, 13);
    if (tr == nullptr) {
        std::printf("read_ahead_train_test: %s\n", err.c_str());
        return 1;
    }
    cudaStream_t st;
    cudaStreamCreate(&st);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    uint16_t* dx = nullptr;
    float* dz = nullptr;
    cudaMalloc(&dx, (size_t) 2 * ROWS * N * 2);
    cudaMalloc(&dz, (size_t) 2 * ROWS * NE * 4);
    // host reference sums: per source layer, [x 1]^T [x 1] and [x 1]^T z, in double from the BF16 values the device sees
    const int M = N + 1, S = L - LEAD;
    std::vector<double> A((size_t) S * M * M, 0.0), C((size_t) S * M * NE, 0.0);
    uint64_t paired = 0;
    // each layer's logits: a fixed map of the input LEAD layers before, a bias, and noise
    std::vector<float> Wt((size_t) L * N * NE), bt((size_t) L * NE);
    for (auto& v : Wt) v = 0.5f * nd(rng);
    for (auto& v : bt) v = 2.0f * nd(rng);
    auto chunk_data = [&](int64_t T, std::vector<std::vector<uint16_t>>& xs, std::vector<std::vector<float>>& zs) {
        xs.assign(L, std::vector<uint16_t>((size_t) T * N));
        zs.assign(L, std::vector<float>((size_t) T * NE));
        for (int l = 0; l < L; ++l)
            for (auto& v : xs[(size_t) l]) v = bf16(nd(rng));
        for (int l = 0; l < L; ++l)
            for (int64_t t = 0; t < T; ++t)
                for (int e = 0; e < NE; ++e) {
                    double z = bt[(size_t) l * NE + e] + 0.1 * nd(rng);
                    for (int i = 0; l >= LEAD && i < N; ++i)
                        z += from_bf16(xs[(size_t) (l - LEAD)][(size_t) t * N + i]) * Wt[((size_t) l * N + i) * NE + e];
                    zs[(size_t) l][(size_t) t * NE + e] = (float) z;
                }
    };
    auto add_ref = [&](int s, int64_t T, const std::vector<uint16_t>& x, const std::vector<float>& z) {
        for (int64_t t = 0; t < T; ++t) {
            double xr[M];
            for (int i = 0; i < N; ++i) xr[i] = from_bf16(x[(size_t) t * N + i]);
            xr[N] = 1.0;
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < M; ++j) A[((size_t) s * M + i) * M + j] += xr[i] * xr[j];
                for (int e = 0; e < NE; ++e)
                    C[((size_t) s * M + i) * NE + e] += xr[i] * from_bf16(bf16(z[(size_t) t * NE + e]));
            }
        }
    };
    auto feed = [&](int l, int64_t p0, int64_t T, const std::vector<uint16_t>& x, const std::vector<float>& z, int buf) {
        cudaMemcpyAsync(dx + (size_t) buf * ROWS * N, x.data(), (size_t) T * N * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(dz + (size_t) buf * ROWS * NE, z.data(), (size_t) T * NE * 4, cudaMemcpyHostToDevice, st);
        tr->add(l, p0, T, dx + (size_t) buf * ROWS * N, dz + (size_t) buf * ROWS * NE, st);
        cudaStreamSynchronize(st);   // the host vectors are reused
    };
    // chunks in order through every layer: all pairs count
    int64_t p0 = 0;
    for (const int64_t T : {40, 48, 17, 33}) {
        std::vector<std::vector<uint16_t>> xs;
        std::vector<std::vector<float>> zs;
        chunk_data(T, xs, zs);
        for (int l = 0; l < L; ++l) {
            feed(l, p0, T, xs[(size_t) l], zs[(size_t) l], 0);
            if (l >= LEAD) add_ref(l - LEAD, T, xs[(size_t) (l - LEAD)], zs[(size_t) l]);
        }
        paired += (uint64_t) T;
        p0 += T;
    }
    // a chunk longer than the sums take: left out
    for (int l = 0; l < L; ++l) tr->add(l, p0, ROWS + 1, nullptr, nullptr, st);   // refused before reading anything
    // layer-major groups: every chunk of a group at layer l, then at l + 1; the second group's chunks fill the rows kept
    for (const std::vector<int64_t>& group : {std::vector<int64_t>{20, 20}, std::vector<int64_t>{16, 16, 16}}) {
        std::vector<std::vector<std::vector<uint16_t>>> xs(group.size());
        std::vector<std::vector<std::vector<float>>> zs(group.size());
        for (size_t c = 0; c < group.size(); ++c) chunk_data(group[c], xs[c], zs[c]);
        for (int l = 0; l < L; ++l) {
            int64_t q = p0;
            for (size_t c = 0; c < group.size(); ++c) {
                feed(l, q, group[c], xs[c][(size_t) l], zs[c][(size_t) l], (int) (c % 2));
                if (l >= LEAD) add_ref(l - LEAD, group[c], xs[c][(size_t) (l - LEAD)], zs[c][(size_t) l]);
                q += group[c];
            }
        }
        for (const int64_t T : group) {
            paired += (uint64_t) T;
            p0 += T;
        }
    }
    std::printf("tokens paired: %llu (expected %llu)\n", (unsigned long long) tr->tokens(), (unsigned long long) paired);
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_read_ahead_train_test.pred").string();
    const bool saved = tr->save(path, K, 0x1234, err);
    basalt::core::ReadAheadPredictor p;
    const bool loaded = saved && basalt::core::load_read_ahead_predictor(path, p, err);
    std::filesystem::remove(path);
    if (!loaded) {
        std::printf("read_ahead_train_test: %s\n", err.c_str());
        return 1;
    }
    // the reference solve, then each int8 row against it: within half a step of its block plus 1% of the block's
    // largest value (the device sums run in FP32)
    double worst = 0.0, worst_b = 0.0;
    for (int s = 0; s < S; ++s) {
        std::vector<double> a(A.begin() + (size_t) s * M * M, A.begin() + (size_t) (s + 1) * M * M), W((size_t) M * NE);
        if (!basalt::core::ridge_solve(a, C.data() + (size_t) s * M * NE, M, NE, 1e-2, W.data())) {
            std::printf("read_ahead_train_test: the reference is not positive definite\n");
            return 1;
        }
        const int t = s + LEAD;
        for (int e = 0; e < NE; ++e) {
            for (int b = 0; b < N / 32; ++b) {
                double amax = 0.0;
                for (int i = b * 32; i < b * 32 + 32; ++i) amax = std::max(amax, std::fabs(W[(size_t) i * NE + e]));
                const double step = amax / 127.0;
                for (int i = b * 32; i < b * 32 + 32; ++i) {
                    const double q = p.q[((size_t) t * NE + e) * N + i] * (double) p.s[((size_t) t * NE + e) * (N / 32) + b];
                    worst = std::max(worst, (std::fabs(q - W[(size_t) i * NE + e]) - 0.5 * step) / amax);
                }
            }
            worst_b = std::max(worst_b, std::fabs(p.b[(size_t) t * NE + e] - W[(size_t) N * NE + e]) /
                                            (std::fabs(W[(size_t) N * NE + e]) + 1.0));
        }
    }
    std::printf("rows: worst error past half a step %.2e of the block's largest; bias worst %.2e (relative to 1 + its size)\n", worst, worst_b);
    const bool ok = tr->tokens() == paired && p.tokens == paired && p.fingerprint == 0x1234 && p.k == K &&
                    p.lead == LEAD && worst < 1e-2 && worst_b < 1e-2;
    std::printf("read_ahead_train_test: %s\n", ok ? "all passed" : "FAILED");
    cudaFree(dx);
    cudaFree(dz);
    cudaStreamDestroy(st);
    return ok ? 0 : 1;
}
