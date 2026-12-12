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
                                          std::string& err, int64_t piece) {
    auto t = std::make_unique<ReadAheadTrainer>();
    if (!t->init(n_layers, n_embd, n_expert, lead, rows, piece, err)) return nullptr;
    g_active = std::move(t);
    return g_active.get();
}

size_t ReadAheadTrainer::device_bytes(int n_layers, int n_embd, int n_expert, int lead, int64_t piece) {
    const size_t src = (size_t) std::max(0, n_layers - lead), N = (size_t) n_embd, NE = (size_t) n_expert;
    return src * (N * N + N + N * NE + NE) * 4 + (size_t) piece * (N + NE + 1) * 2;
}

bool ReadAheadTrainer::init(int n_layers, int n_embd, int n_expert, int lead, int64_t rows, int64_t piece,
                            std::string& err) {
    n_layers_ = n_layers;
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    lead_ = lead;
    rows_ = rows;
    piece_ = piece;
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
                    cudaMalloc(&xd_, (size_t) piece * N * 2) == cudaSuccess &&
                    cudaMalloc(&zb_, (size_t) piece * NE * 2) == cudaSuccess &&
                    cudaMalloc(&ones_, (size_t) piece * 2) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        err = "read-ahead-train: no VRAM for the sums (" +
              std::to_string(device_bytes(n_layers, n_embd, n_expert, lead, piece) >> 20) + " MiB)";
        return false;
    }
    if (cudaHostAlloc((void**) &ring_, host_bytes(n_embd, lead, rows), cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        ring_ = nullptr;
        err = "read-ahead-train: no page-locked RAM for the rows (" + std::to_string(host_bytes(n_embd, lead, rows) >> 20) +
              " MiB)";
        return false;
    }
    cudaMemset(A_, 0, src * N * N * 4);
    cudaMemset(ax_, 0, src * N * 4);
    cudaMemset(C_, 0, src * N * NE * 4);
    cudaMemset(cz_, 0, src * NE * 4);
    const std::vector<uint16_t> one((size_t) piece, 0x3F80);   // bf16 1.0
    cudaMemcpy(ones_, one.data(), (size_t) piece * 2, cudaMemcpyHostToDevice);
    n_.assign(src, 0);
    entries_.assign((size_t) lead, {});
    return true;
}

ReadAheadTrainer::~ReadAheadTrainer() {
    for (void* p : {(void*) A_, (void*) ax_, (void*) C_, (void*) cz_, (void*) xd_, (void*) zb_, (void*) ones_})
        if (p != nullptr) cudaFree(p);
    if (ring_ != nullptr) cudaFreeHost(ring_);
    if (handle_ != nullptr) cublasDestroy((cublasHandle_t) handle_);
}

void ReadAheadTrainer::add(int l, int64_t p0, int64_t T, const uint16_t* x, const float* logits, void* stream) {
    if (handle_ == nullptr || l < 0 || l >= n_layers_ || T < 1) return;
    if (T > rows_) {
        if (!too_long_) basalt::log::warn("read-ahead-train", "a prompt chunk of %lld tokens is longer than the rows kept (%lld); left out",
                                          (long long) T, (long long) rows_);
        too_long_ = true;
        return;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    cublasHandle_t h = (cublasHandle_t) handle_;
    cublasSetStream(h, cs);
    const int N = n_embd_, NE = n_expert_;
    const size_t b = (size_t) (l % lead_);   // the buffer of layer l, and of the layer `lead` before it
    std::vector<Entry>& es = entries_[b];
    uint16_t* const buf = ring_ + b * (size_t) rows_ * (size_t) N;
    auto find = [&]() -> Entry* {
        for (Entry& e : es)
            if (e.p0 == p0 && e.T == T) return &e;
        return nullptr;
    };
    Entry* e = find();
    if (l >= lead_ && e != nullptr && e->layer == l - lead_) {
        // cuBLAS is column-major: a row-major [r][N] block is an N x r matrix with leading dimension N
        const int s = l - lead_;
        float* A = A_ + (size_t) s * N * N;
        float* C = C_ + (size_t) s * N * NE;   // row-major [N][NE] = column-major NE x N
        const float one = 1.0f;
        for (int64_t o = 0; o < T; o += piece_) {
            const int r = (int) std::min(piece_, T - o);
            cudaMemcpyAsync(xd_, buf + (size_t) (e->off + o) * N, (size_t) r * N * 2, cudaMemcpyHostToDevice, cs);
            to_bf16(logits + (size_t) o * NE, zb_, (int64_t) r * NE, stream);
            const cublasStatus_t st[4] = {
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, N, N, r, &one, xd_, CUDA_R_16BF, N, xd_, CUDA_R_16BF, N, &one, A,
                             CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, r, &one, xd_, CUDA_R_16BF, N, ones_, CUDA_R_16BF, r, &one,
                             ax_ + (size_t) s * N, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, NE, N, r, &one, zb_, CUDA_R_16BF, NE, xd_, CUDA_R_16BF, N, &one, C,
                             CUDA_R_32F, NE, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, NE, 1, r, &one, zb_, CUDA_R_16BF, NE, ones_, CUDA_R_16BF, r, &one,
                             cz_ + (size_t) s * NE, CUDA_R_32F, NE, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)};
            for (const cublasStatus_t q : st)
                if (q != CUBLAS_STATUS_SUCCESS) {
                    basalt::log::error("read-ahead-train", "a sum's product failed (cuBLAS status %d); learning stops", (int) q);
                    cublasDestroy(h);
                    handle_ = nullptr;
                    return;
                }
        }
        n_[(size_t) s] += (uint64_t) T;
    }
    if (l >= n_layers_ - lead_) return;   // no router `lead` layers on
    // a source layer: its rows go in this chunk's place, else after the rows of layer l already kept (the rows of
    // other layers are spent)
    if (e == nullptr) {
        es.erase(std::remove_if(es.begin(), es.end(), [&](const Entry& q) { return q.layer != l; }), es.end());
        int64_t end = 0;
        for (const Entry& q : es) end = std::max(end, q.off + q.T);
        if (end + T > rows_) {
            es.clear();
            end = 0;
        }
        es.push_back(Entry{l, p0, T, end});
        e = &es.back();
    }
    e->layer = l;
    cudaMemcpyAsync(buf + (size_t) e->off * N, x, (size_t) T * N * 2, cudaMemcpyDeviceToHost, cs);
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
