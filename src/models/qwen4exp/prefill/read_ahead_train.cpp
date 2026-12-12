// src/models/qwen4exp/prefill/read_ahead_train.cpp - --read-ahead-train: the read-ahead predictor's sums and solve.
#include "basalt/models/qwen4exp/prefill/read_ahead_train.hpp"

#include "basalt/core/read_ahead_predictor.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>

namespace basalt::prefill {

namespace {
std::unique_ptr<ReadAheadTrainer> g_active;
constexpr double kRidge = 1e-2;   // the ridge, a fraction of the mean diagonal of A
constexpr int kSolveThreads = 4;
}  // namespace

ReadAheadTrainer* ReadAheadTrainer::active() { return g_active.get(); }

ReadAheadTrainer* ReadAheadTrainer::start(int n_layers, int n_embd, int n_expert, int lead, int64_t rows,
                                          std::string& err) {
    auto t = std::make_unique<ReadAheadTrainer>();
    if (!t->init(n_layers, n_embd, n_expert, lead, rows, err)) return nullptr;
    g_active = std::move(t);
    return g_active.get();
}

size_t ReadAheadTrainer::device_bytes(int n_layers, int n_embd, int n_expert, int lead, int64_t rows) {
    const size_t src = (size_t) std::max(0, n_layers - lead), N = (size_t) n_embd, NE = (size_t) n_expert;
    return src * (N * N + N + N * NE + NE) * 4 + (size_t) rows * (lead * N + NE + 1) * 2;
}

bool ReadAheadTrainer::init(int n_layers, int n_embd, int n_expert, int lead, int64_t rows, std::string& err) {
    n_layers_ = n_layers;
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    lead_ = lead;
    rows_ = rows;
    cudaGetDevice(&device_);
    const size_t src = (size_t) (n_layers - lead), N = (size_t) n_embd, NE = (size_t) n_expert;
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "read-ahead-train: cublasCreate failed";
        return false;
    }
    handle_ = h;
    const bool ok = cudaMalloc(&A_, src * N * N * 4) == cudaSuccess && cudaMalloc(&ax_, src * N * 4) == cudaSuccess &&
                    cudaMalloc(&C_, src * N * NE * 4) == cudaSuccess && cudaMalloc(&cz_, src * NE * 4) == cudaSuccess &&
                    cudaMalloc(&ring_, (size_t) lead * rows * N * 2) == cudaSuccess &&
                    cudaMalloc(&zb_, (size_t) rows * NE * 2) == cudaSuccess &&
                    cudaMalloc(&ones_, (size_t) rows * 2) == cudaSuccess;
    if (!ok) {
        err = "read-ahead-train: no VRAM for the sums (" + std::to_string(device_bytes(n_layers, n_embd, n_expert, lead, rows) >> 20) +
              " MiB)";
        return false;
    }
    cudaMemset(A_, 0, src * N * N * 4);
    cudaMemset(ax_, 0, src * N * 4);
    cudaMemset(C_, 0, src * N * NE * 4);
    cudaMemset(cz_, 0, src * NE * 4);
    const std::vector<uint16_t> one((size_t) rows, 0x3F80);   // bf16 1.0
    cudaMemcpy(ones_, one.data(), (size_t) rows * 2, cudaMemcpyHostToDevice);
    n_.assign(src, 0);
    tags_.assign((size_t) lead, Tag{});
    return true;
}

ReadAheadTrainer::~ReadAheadTrainer() {
    for (void* p : {(void*) A_, (void*) ax_, (void*) C_, (void*) cz_, (void*) ring_, (void*) zb_, (void*) ones_})
        if (p != nullptr) cudaFree(p);
    if (handle_ != nullptr) cublasDestroy((cublasHandle_t) handle_);
}

void ReadAheadTrainer::add(int l, int64_t p0, int64_t T, const uint16_t* x, const float* logits, void* stream) {
    if (handle_ == nullptr || l < 0 || l >= n_layers_ || T < 1) return;
    if (T > rows_) {
        if (!too_long_) basalt::log::warn("read-ahead-train", "a prompt chunk of %lld tokens is longer than the sums take (%lld); left out",
                                          (long long) T, (long long) rows_);
        too_long_ = true;
        return;
    }
    cublasHandle_t h = (cublasHandle_t) handle_;
    cublasSetStream(h, (cudaStream_t) stream);
    const int N = n_embd_, NE = n_expert_, t = (int) T;
    const int slot = l % lead_;
    uint16_t* xs = ring_ + (size_t) slot * rows_ * N;
    const float one = 1.0f;
    const Tag& tag = tags_[(size_t) slot];
    if (l >= lead_ && tag.layer == l - lead_ && tag.p0 == p0 && tag.T == T) {
        // cuBLAS is column-major: a row-major [T][N] block is an N x T matrix with leading dimension N
        const int s = l - lead_;
        float* A = A_ + (size_t) s * N * N;
        float* C = C_ + (size_t) s * N * NE;   // row-major [N][NE] = column-major NE x N
        to_bf16(logits, zb_, T * NE, stream);
        const cublasStatus_t st[4] = {
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, N, N, t, &one, xs, CUDA_R_16BF, N, xs, CUDA_R_16BF, N, &one, A,
                         CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, t, &one, xs, CUDA_R_16BF, N, ones_, CUDA_R_16BF, t, &one,
                         ax_ + (size_t) s * N, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, NE, N, t, &one, zb_, CUDA_R_16BF, NE, xs, CUDA_R_16BF, N, &one, C,
                         CUDA_R_32F, NE, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, NE, 1, t, &one, zb_, CUDA_R_16BF, NE, ones_, CUDA_R_16BF, t, &one,
                         cz_ + (size_t) s * NE, CUDA_R_32F, NE, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)};
        for (const cublasStatus_t e : st)
            if (e != CUBLAS_STATUS_SUCCESS) {
                basalt::log::error("read-ahead-train", "a sum's product failed (cuBLAS status %d); learning stops", (int) e);
                cublasDestroy(h);
                handle_ = nullptr;
                return;
            }
        n_[(size_t) s] += (uint64_t) T;
    }
    if (l < n_layers_ - lead_) {   // a source layer: its rows wait for the router `lead` layers on
        cudaMemcpyAsync(xs, x, (size_t) T * N * 2, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
        tags_[(size_t) slot] = Tag{l, p0, T};
    }
}

bool ReadAheadTrainer::save(const std::string& path, int k, uint64_t fingerprint, std::string& err) {
    if (handle_ == nullptr) {
        err = "read-ahead-train: no sums";
        return false;
    }
    cudaSetDevice(device_);
    cudaDeviceSynchronize();
    const int N = n_embd_, NE = n_expert_, M = N + 1, src = n_layers_ - lead_;
    basalt::core::ReadAheadPredictor p;
    p.resize(n_layers_, N, NE, k, lead_);
    p.tokens = tokens();
    p.fingerprint = fingerprint;
    std::atomic<int> next{0}, failed{-1};
    auto work = [&] {
        cudaSetDevice(device_);
        std::vector<float> a((size_t) N * N), c((size_t) N * NE), ax((size_t) N), cz((size_t) NE);
        std::vector<double> A((size_t) M * M), C((size_t) M * NE), W((size_t) M * NE);
        for (int s = next++; s < src; s = next++) {
            if (n_[(size_t) s] == 0) continue;   // never paired: the layer predicts nothing
            cudaMemcpy(a.data(), A_ + (size_t) s * N * N, a.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), C_ + (size_t) s * N * NE, c.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ax.data(), ax_ + (size_t) s * N, ax.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(cz.data(), cz_ + (size_t) s * NE, cz.size() * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) A[(size_t) i * M + j] = a[(size_t) i * N + j];
                A[(size_t) i * M + N] = A[(size_t) N * M + i] = ax[(size_t) i];
                for (int e = 0; e < NE; ++e) C[(size_t) i * NE + e] = c[(size_t) i * NE + e];
            }
            A[(size_t) N * M + N] = (double) n_[(size_t) s];
            for (int e = 0; e < NE; ++e) C[(size_t) N * NE + e] = cz[(size_t) e];
            if (!basalt::core::ridge_solve(A, C.data(), M, NE, kRidge, W.data())) {
                failed = s;
                continue;
            }
            p.set_layer(s + lead_, W.data());
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < kSolveThreads; ++i) th.emplace_back(work);
    for (auto& t : th) t.join();
    if (failed >= 0) {
        err = "read-ahead-train: layer " + std::to_string(failed.load() + lead_) + "'s sums are not positive definite";
        return false;
    }
    return basalt::core::save_read_ahead_predictor(path, p, err);
}

}  // namespace basalt::prefill
