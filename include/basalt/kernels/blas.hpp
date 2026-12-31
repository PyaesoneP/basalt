// include/basalt/kernels/blas.hpp - 16-bit matrix products on cuBLAS, called like the other kernels.
#pragma once

#include "basalt/kernels/bf16_gemv.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

/// C = alpha op(A) B + beta C in cuBLAS's column-major terms: op(A) is m x k (A transposed when `ta`), B k x n, C m x n;
/// A and B are BF16, C fp32 or BF16. `batch` products lie `sa`, `sb` and `sc` values apart.
struct Gemm {
    void* blas = nullptr;   ///< blas_open's
    bool ta = false;
    int m = 0, n = 0, k = 0;
    float alpha = 1.f, beta = 0.f;
    const uint16_t *a = nullptr, *b = nullptr;
    void* c = nullptr;
    int lda = 0, ldb = 0, ldc = 0;
    bool c_bf16 = false;
    int batch = 1;
    int64_t sa = 0, sb = 0, sc = 0;
};
/// Throws when cuBLAS refuses the product.
void gemm(const Gemm& g, void* stream);

/// A cuBLAS handle for one thread's products; null when cuBLAS cannot start.
void* blas_open();
void blas_close(void* blas);

/// What row_product runs with, for one thread: handles, and memory on the card for cuBLAS's own use.
struct RowBlas {
    void *blas = nullptr, *lt = nullptr;
    void* work = nullptr;
    size_t work_bytes = 0;
};
/// Opens the handles; `work` is the caller's.
bool row_blas_open(RowBlas& b, std::string& err);
void row_blas_close(RowBlas& b);
void row_blas_work(RowBlas& b, void* work, size_t bytes);

/// y[T, N] = x[T, K] . w[N, K]^T + beta y, row-major; x and w in `fmt`, y fp32, its rows `ldy` values apart (0: N).
struct RowProduct {
    const uint16_t *x = nullptr, *w = nullptr;
    float* y = nullptr;
    int64_t T = 0, N = 0, K = 0, ldy = 0;
    W16 fmt = W16::F16;
    float beta = 0.f;
};
/// One algorithm for a matrix's shape at every T, so that a row's bits do not depend on how many rows share its launch.
/// Exits when cuBLAS refuses the product.
void row_product(const RowBlas& b, const RowProduct& p, void* stream);

}  // namespace basalt::kernels
