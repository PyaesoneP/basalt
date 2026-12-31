// src/kernels/blas.cpp - see blas.hpp.
#include "basalt/kernels/blas.hpp"

#include <cublas_v2.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {

void gemm(const Gemm& g, void* stream) {
    const cublasHandle_t h = (cublasHandle_t) g.blas;
    const cudaDataType ct = g.c_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    const cublasOperation_t ta = g.ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasSetStream(h, (cudaStream_t) stream);
    const cublasStatus_t s =
        g.batch == 1 ? cublasGemmEx(h, ta, CUBLAS_OP_N, g.m, g.n, g.k, &g.alpha, g.a, CUDA_R_16BF, g.lda, g.b, CUDA_R_16BF, g.ldb,
                                    &g.beta, g.c, ct, g.ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
                     : cublasGemmStridedBatchedEx(h, ta, CUBLAS_OP_N, g.m, g.n, g.k, &g.alpha, g.a, CUDA_R_16BF, g.lda, g.sa, g.b,
                                                  CUDA_R_16BF, g.ldb, g.sb, &g.beta, g.c, ct, g.ldc, g.sc, g.batch,
                                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("a BF16 product failed (cuBLAS " + std::to_string((int) s) + ")");
}

void* blas_open() {
    cublasHandle_t h = nullptr;
    return cublasCreate(&h) == CUBLAS_STATUS_SUCCESS ? h : nullptr;
}

void blas_close(void* blas) {
    if (blas != nullptr) cublasDestroy((cublasHandle_t) blas);
}

}  // namespace basalt::kernels
