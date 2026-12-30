// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/exl3_native.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <utility>

namespace basalt::prefill {
namespace {

// Handles made ahead of time per device, taken by the first Gemm that starts there.
kernels::RowBlas g_prepared[16];

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev].blas != nullptr) return true;
    return kernels::row_blas_open(g_prepared[dev], err);
}

Gemm::~Gemm() {
    void* const work = blas_.work;
    kernels::row_blas_close(blas_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (work) cudaFree(work);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && g_prepared[dev].blas != nullptr) blas_ = std::exchange(g_prepared[dev], {});
    else if (!kernels::row_blas_open(blas_, err)) return false;
    stream_ = stream;
    external_ = true;
    rebind(scratch, scratch_elems, workspace, ws_bytes);
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    kernels::row_blas_work(blas_, workspace, ws_bytes);
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    if (!kernels::row_blas_open(blas_, err)) return false;
    stream_ = stream;
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    void* work = nullptr;
    if (const cudaError_t e = cudaMalloc(&work, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    kernels::row_blas_work(blas_, work, ws);
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    kernels::row_product(blas_, {X, W, Y, T, N, K, ldy, kernels::W16::Bf16, beta}, stream_);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    w16_w(X, W, basalt::kernels::W16::Bf16, Y, T, N, K, ldy);
}

void Gemm::w16_w(const uint16_t* X, const uint16_t* W, basalt::kernels::W16 fmt, float* Y, int64_t T, int64_t N, int64_t K,
                 int64_t ldy) {
    const bool f16 = fmt == basalt::kernels::W16::F16;
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            if (f16) {
                basalt::kernels::hc8_dequant_f16(v, r0, n, scratch_, stream_);
                this->f16(X, scratch_, Y + r0, T, n, K, ldy);
            } else {
                basalt::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
                bf16(X, scratch_, Y + r0, T, n, K, ldy);
            }
        }
        return;
    }
    if (f16) this->f16(X, W, Y, T, N, K, ldy);
    else bf16(X, W, Y, T, N, K, ldy);
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    basalt::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    kernels::row_product(blas_, {X, W, Y, T, N, K, ldy, kernels::W16::F16, beta}, stream_);
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices (EXL3: whole 128-row blocks, its rotation's unit).
        int64_t rows = scratch_elems_ / K;
        if (basalt::kernels::exl3n::is_type(ggml_type)) rows -= rows % 128;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

}  // namespace basalt::prefill
