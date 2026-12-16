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
#include <new>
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

size_t ReadAheadTrainer::block_floats(int n_embd, int n_expert) {
    const size_t N = (size_t) n_embd, NE = (size_t) n_expert;
    return N * N + N + N * NE + NE;
}

size_t ReadAheadTrainer::device_bytes(int n_embd, int n_expert, int64_t piece) {
    return block_floats(n_embd, n_expert) * 4 + (size_t) piece * (size_t) (n_embd + n_expert + 1) * 2;
}

size_t ReadAheadTrainer::host_bytes(int n_layers, int n_embd, int n_expert, int lead, int64_t rows) {
    return ((size_t) std::max(0, n_layers - lead) + kStages) * block_floats(n_embd, n_expert) * 4 +
           (size_t) lead * (size_t) rows * (size_t) n_embd * 2;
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
    const size_t src = (size_t) (n_layers - lead), N = (size_t) n_embd, NE = (size_t) n_expert,
                 B = block_floats(n_embd, n_expert);
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "read-ahead-train: cublasCreate failed";
        return false;
    }
    handle_ = h;
    const bool ok = cudaMalloc(&part_, B * 4) == cudaSuccess && cudaMalloc(&xd_, (size_t) piece * N * 2) == cudaSuccess &&
                    cudaMalloc(&zb_, (size_t) piece * NE * 2) == cudaSuccess &&
                    cudaMalloc(&ones_, (size_t) piece * 2) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        err = "read-ahead-train: no VRAM for the sums (" + std::to_string(device_bytes(n_embd, n_expert, piece) >> 20) + " MiB)";
        return false;
    }
    bool host_ok = cudaHostAlloc((void**) &ring_, (size_t) lead * rows * N * 2, cudaHostAllocPortable) == cudaSuccess;
    for (int i = 0; host_ok && i < kStages; ++i)
        host_ok = cudaHostAlloc((void**) &stage_[i], B * 4, cudaHostAllocPortable) == cudaSuccess &&
                  cudaEventCreateWithFlags((cudaEvent_t*) &ev_[i], cudaEventDisableTiming) == cudaSuccess;
    if (host_ok) {
        try {
            sums_.assign(src * B, 0.0f);
        } catch (const std::bad_alloc&) {
            host_ok = false;
        }
    }
    if (!host_ok) {
        (void) cudaGetLastError();
        err = "read-ahead-train: no RAM for the sums and rows (" +
              std::to_string(host_bytes(n_layers, n_embd, n_expert, lead, rows) >> 20) + " MiB)";
        return false;
    }
    const std::vector<uint16_t> one((size_t) piece, 0x3F80);   // bf16 1.0
    if (cudaMemset(part_, 0, B * 4) != cudaSuccess ||
        cudaMemcpy(ones_, one.data(), (size_t) piece * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("read-ahead-train: the sums' first values: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    n_.assign(src, 0);
    entries_.assign((size_t) lead, {});
    adder_ = std::thread([this] { add_loop(); });
    return true;
}

ReadAheadTrainer::~ReadAheadTrainer() {
    if (adder_.joinable()) {
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        adder_.join();
    }
    for (void* p : {(void*) part_, (void*) xd_, (void*) zb_, (void*) ones_})
        if (p != nullptr) cudaFree(p);
    if (ring_ != nullptr) cudaFreeHost(ring_);
    for (int i = 0; i < kStages; ++i) {
        if (stage_[i] != nullptr) cudaFreeHost(stage_[i]);
        if (ev_[i] != nullptr) cudaEventDestroy((cudaEvent_t) ev_[i]);
    }
    if (handle_ != nullptr) cublasDestroy((cublasHandle_t) handle_);
}

// The adder: a flushed partial, once its copy lands, is added into its source layer's sums.
void ReadAheadTrainer::add_loop() {
    cudaSetDevice(device_);
    const size_t B = block_floats(n_embd_, n_expert_);
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || !jobs_.empty(); });
        if (jobs_.empty()) return;   // quit, nothing left
        const Job j = jobs_.front();
        jobs_.erase(jobs_.begin());
        lk.unlock();
        const cudaError_t ce = cudaEventSynchronize((cudaEvent_t) ev_[j.stage]);
        if (ce != cudaSuccess) stop("a flushed partial's copy", (int) ce);   // its sums are left as they were
        float* dst = sums_.data() + (size_t) j.src * B;
        const float* from = stage_[j.stage];
        if (ce == cudaSuccess)
            for (size_t i = 0; i < B; ++i) dst[i] += from[i];
        lk.lock();
        busy_[j.stage] = false;
        cv_.notify_all();
    }
}

void ReadAheadTrainer::stop(const char* what, int code) {
    if (!failed_.exchange(true))
        basalt::log::error("read-ahead-train", "%s failed (%s); learning stops and no predictor is saved", what,
                           cudaGetErrorString((cudaError_t) code));
}

bool ReadAheadTrainer::flush(void* stream) {
    if (cur_src_ < 0) return true;
    const size_t B = block_floats(n_embd_, n_expert_);
    const int i = next_stage_;
    next_stage_ = (next_stage_ + 1) % kStages;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !busy_[i]; });
    cudaStream_t cs = (cudaStream_t) stream;
    cudaError_t ce = cudaMemcpyAsync(stage_[i], part_, B * 4, cudaMemcpyDeviceToHost, cs);
    if (ce == cudaSuccess) ce = cudaEventRecord((cudaEvent_t) ev_[i], cs);
    if (ce == cudaSuccess) ce = cudaMemsetAsync(part_, 0, B * 4, cs);
    const int src = cur_src_;
    cur_src_ = -1;
    if (ce != cudaSuccess) {
        lk.unlock();
        stop("a partial's flush", (int) ce);
        return false;
    }
    busy_[i] = true;
    jobs_.push_back(Job{i, src});
    cv_.notify_all();
    return true;
}

void ReadAheadTrainer::add(int l, int64_t p0, int64_t T, const uint16_t* x, const float* logits, void* stream) {
    if (handle_ == nullptr || failed_ || l < 0 || l >= n_layers_ || T < 1) return;
    if (T > rows_) {
        if (!too_long_) basalt::log::warn("read-ahead-train", "a prompt chunk of %lld tokens is longer than the rows kept (%lld); left out",
                                          (long long) T, (long long) rows_);
        too_long_ = true;
        return;
    }
    stream_ = stream;
    cudaStream_t cs = (cudaStream_t) stream;
    cublasHandle_t h = (cublasHandle_t) handle_;
    if (const cublasStatus_t q = cublasSetStream(h, cs); q != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("read-ahead-train", "the sums' stream was not set (cuBLAS status %d); learning stops", (int) q);
        failed_ = true;
        return;
    }
    const int N = n_embd_, NE = n_expert_;
    const size_t b = (size_t) (l % lead_);   // the buffer of layer l, and of the layer `lead` before it
    std::vector<Entry>& es = entries_[b];
    uint16_t* const buf = ring_ + b * (size_t) rows_ * (size_t) N;
    Entry* e = nullptr;
    for (Entry& q : es)
        if (q.p0 == p0 && q.T == T) e = &q;
    if (l >= lead_ && e != nullptr && e->layer == l - lead_) {
        const int s = l - lead_;
        if (s != cur_src_) {   // the partial holds one source layer at a time
            if (!flush(stream)) return;
            cur_src_ = s;
        }
        // cuBLAS is column-major: a row-major [r][N] block is an N x r matrix with leading dimension N
        float* A = part_;
        float* ax = A + (size_t) N * N;
        float* C = ax + N;   // row-major [N][NE] = column-major NE x N
        float* cz = C + (size_t) N * NE;
        const float one = 1.0f;
        for (int64_t o = 0; o < T; o += piece_) {
            const int r = (int) std::min(piece_, T - o);
            if (const cudaError_t ce = cudaMemcpyAsync(xd_, buf + (size_t) (e->off + o) * N, (size_t) r * N * 2,
                                                       cudaMemcpyHostToDevice, cs);
                ce != cudaSuccess) {
                stop("a piece's rows' copy", (int) ce);
                return;
            }
            to_bf16(logits + (size_t) o * NE, zb_, (int64_t) r * NE, stream);
            const cublasStatus_t st[4] = {
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, N, N, r, &one, xd_, CUDA_R_16BF, N, xd_, CUDA_R_16BF, N, &one, A,
                             CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, 1, r, &one, xd_, CUDA_R_16BF, N, ones_, CUDA_R_16BF, r, &one,
                             ax, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, NE, N, r, &one, zb_, CUDA_R_16BF, NE, xd_, CUDA_R_16BF, N, &one, C,
                             CUDA_R_32F, NE, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, NE, 1, r, &one, zb_, CUDA_R_16BF, NE, ones_, CUDA_R_16BF, r, &one,
                             cz, CUDA_R_32F, NE, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)};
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
    if (const cudaError_t ce = cudaMemcpyAsync(buf + (size_t) e->off * N, x, (size_t) T * N * 2, cudaMemcpyDeviceToHost, cs);
        ce != cudaSuccess)
        stop("a source layer's rows' copy", (int) ce);
}

bool ReadAheadTrainer::save(const std::string& path, int k, uint64_t fingerprint, std::string& err) {
    if (handle_ == nullptr) {
        err = "read-ahead-train: no sums";
        return false;
    }
    cudaSetDevice(device_);
    (void) flush(stream_);   // a failure here sets failed_, checked below once the adder is idle
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] {
            bool idle = jobs_.empty();
            for (int i = 0; i < kStages; ++i) idle = idle && !busy_[i];
            return idle;
        });
    }
    if (failed_) {
        err = "read-ahead-train: a copy feeding the sums failed, so they are incomplete";
        return false;
    }
    const int N = n_embd_, NE = n_expert_, M = N + 1, src = n_layers_ - lead_;
    const size_t B = block_floats(N, NE);
    basalt::core::ReadAheadPredictor p;
    p.resize(n_layers_, N, NE, k, lead_);
    p.tokens = tokens();
    p.fingerprint = fingerprint;
    std::atomic<int> next{0}, failed{-1};
    auto work = [&] {
        std::vector<double> A((size_t) M * M), C((size_t) M * NE), W((size_t) M * NE);
        for (int s = next++; s < src; s = next++) {
            if (n_[(size_t) s] == 0) continue;   // never paired: the layer predicts nothing
            const float* a = sums_.data() + (size_t) s * B;
            const float* ax = a + (size_t) N * N;
            const float* c = ax + N;
            const float* cz = c + (size_t) N * NE;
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
