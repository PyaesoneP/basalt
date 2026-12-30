// include/basalt/kernels/blas.hpp - BF16 matrix products on cuBLAS, called like the other kernels.
#pragma once

#include <cstdint>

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

}  // namespace basalt::kernels
