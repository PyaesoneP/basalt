// src/kernels/row_product.cpp - rows times a 16-bit matrix, each row's bits its own: see blas.hpp.
#include "basalt/kernels/blas.hpp"
#include "basalt/log.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

namespace basalt::kernels {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "matrix product: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "matrix product: %s: cuBLAS status %d (continuing)", what, (int) s);
}

// A token's output must not depend on how many rows share its launch. cuBLAS picks the kernel, its tiles and its K
// split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk than
// from a 512-row one. One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full window
// is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt. A shape whose algorithm is not valid at every probed width takes cublasGemmEx at every width instead: never
// one width the pinned algorithm and another the heuristic. A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's. The plan is shared by every caller.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

struct Pinned {
    bool tried = false;
    bool ok = false;                      // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;                   // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;                  // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<int64_t, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> bc;   // T -> (X, Y)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // the heuristic's handle

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) PIN_T, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) PIN_T, ldy) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    bool found = false;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    for (int i = 0; ok && i < got && !found; i++) {    // the best that keeps the K reduction in one pass
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1) {
            p.algo = rs[i].algo;
            p.need_ws = rs[i].workspaceSize;
            found = true;
        }
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    ok = ok && found;                       // no split-K 1 candidate: every width takes cublasGemmEx
    for (int64_t t : PIN_PROBE) {           // the same algorithm has to be valid at every width
        if (!ok) break;
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        if (cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        } else {
            cublasLtMatmulHeuristicResult_t chk{};
            ok = cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, bt, ct, ct, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS;
        }
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
    }
    p.ok = ok;
    if (!ok)
        basalt::log::warn("basalt", "matrix product: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    return p;
}

// (X, Y) layouts of one width of a shape, made once.
std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> pinned_layouts(Pinned& p, int type, int64_t N, int64_t K, int64_t T,
                                                                        int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (const auto it = p.bc.find(T); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {nullptr, nullptr};
    }
    return p.bc.emplace(T, std::make_pair(b, c)).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's. Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "matrix product: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

}  // namespace

bool row_blas_open(RowBlas& b, std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "matrix products: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    b.blas = h;
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    note(cublasLtCreate((cublasLtHandle_t*) &b.lt), "cublasLtCreate");   // the pinned algorithms run through it
    return true;
}

void row_blas_close(RowBlas& b) {
    if (b.blas != nullptr) cublasDestroy((cublasHandle_t) b.blas);
    if (b.lt != nullptr) cublasLtDestroy((cublasLtHandle_t) b.lt);
    b = {};
}

void row_blas_work(RowBlas& b, void* work, size_t bytes) {
    b.work = work, b.work_bytes = bytes;
    note(cublasSetWorkspace((cublasHandle_t) b.blas, work, bytes), "cublasSetWorkspace");
}

void row_product(const RowBlas& b, const RowProduct& r, void* stream) {
    if (r.T <= 0 || r.N <= 0) return;
    const int type = r.fmt == W16::F16 ? CUDA_R_16F : CUDA_R_16BF;
    const int64_t ldy = r.ldy > 0 ? r.ldy : r.N;
    const float alpha = 1.0f;
    if (b.lt != nullptr) {
        Pinned& p = pinned(type, r.N, r.K, ldy, b.work_bytes);
        if (p.ok && p.need_ws <= b.work_bytes) {
            const auto [x, y] = pinned_layouts(p, type, r.N, r.K, r.T, ldy);
            cublasLtMatmulHeuristicResult_t chk{};
            if (x != nullptr && cublasLtMatmulAlgoCheck((cublasLtHandle_t) b.lt, p.op, p.a, x, y, y, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS)
                return ck(cublasLtMatmul((cublasLtHandle_t) b.lt, p.op, &alpha, r.w, p.a, r.x, x, &r.beta, r.y, y, r.y, y, &p.algo, b.work,
                                         b.work_bytes, (cudaStream_t) stream),
                          "cublasLtMatmul");
            warn_width_fallback(p, r.T, r.N, r.K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    const cublasHandle_t h = (cublasHandle_t) b.blas;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    ck(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) r.N, (int) r.T, (int) r.K, &alpha, r.w, (cudaDataType_t) type, (int) r.K, r.x,
                    (cudaDataType_t) type, (int) r.K, &r.beta, r.y, CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
}

}  // namespace basalt::kernels
