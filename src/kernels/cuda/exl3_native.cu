// src/kernels/cuda/exl3_native.cu - EXL3 matrices for the main engine (include/basalt/kernels/exl3_native.hpp).
#include "basalt/kernels/exl3_native.hpp"

#include <cstring>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>

#if defined(BASALT_EXL3) && !defined(BASALT_USE_HIP) && !defined(__HIPCC__)
#define BASALT_EXL3_ON 1
#include "basalt/kernels/vendor/exl3/exl3.hpp"
#include <cuda_runtime.h>
#endif

namespace basalt::kernels::exl3n {

void pack_host(int t, int64_t n_in, int64_t n_out, const void* trellis, const void* suh, const void* svh, void* dst) {
    const BlobLayout b = blob_layout(t, n_in, n_out);
    std::memset(dst, 0, b.bytes);
    std::memcpy((char*) dst + b.trellis, trellis, trellis_bytes(t, n_in, n_out));
    std::memcpy((char*) dst + b.suh, suh, (size_t) n_in * 2);
    std::memcpy((char*) dst + b.svh, svh, (size_t) n_out * 2);
}

namespace {
struct Shape { int t, k, n; };
std::shared_mutex g_reg_mu;
std::map<const void*, Shape> g_reg;
}  // namespace
void register_blob(const void* w, int t, int n_in, int n_out) {
    {
        std::unique_lock<std::shared_mutex> lk(g_reg_mu);
        g_reg[w] = Shape{t, n_in, n_out};
    }
#if defined(BASALT_EXL3_ON)
    // the kernels' spare per-stream scratches, once, before any graph capture sees an EXL3 launch
    static std::once_flag pool_once;
    std::call_once(pool_once, [] { prepare_pool(8); });
#endif
}
void unregister_blob(const void* w) {
    std::unique_lock<std::shared_mutex> lk(g_reg_mu);
    g_reg.erase(w);
}
bool blob_shape(const void* w, int& t, int& n_in, int& n_out) {
    std::shared_lock<std::shared_mutex> lk(g_reg_mu);
    const auto it = g_reg.find(w);
    if (it == g_reg.end()) return false;
    t = it->second.t, n_in = it->second.k, n_out = it->second.n;
    return true;
}

#if defined(BASALT_EXL3_ON)
namespace x3 = basalt::kernels::exl3k::exl3;

bool enabled() { return true; }
const char* why_not() { return ""; }

namespace {
x3::Mat mat_of(int t, const void* w, int n_in, int n_out) {
    if (!is_type(t)) throw std::invalid_argument("exl3: not an EXL3 type: " + std::to_string(t));
    const BlobLayout b = blob_layout(t, n_in, n_out);
    x3::Mat m;
    m.trellis = (const uint32_t*) ((const char*) w + b.trellis);
    m.suh = (const uint16_t*) ((const char*) w + b.suh);
    m.svh = (const uint16_t*) ((const char*) w + b.svh);
    m.k = n_in, m.n = n_out, m.K = code_of(t), m.cb = 2;
    if (!x3::supported(m))
        throw std::invalid_argument("exl3: unsupported matrix " + std::to_string(n_in) + " x " + std::to_string(n_out));
    return m;
}
void run(const x3::Mat& m, const float* xf, const void* xq, float* y, int ncols, cudaStream_t s) {
    // in runs of kMaxMvCols activations (each column's bits do not depend on the others)
    for (int c0 = 0; c0 < ncols; c0 += x3::kMaxMvCols) {
        x3::MvJob j;
        j.m = &m;
        j.ncol = ncols - c0 < x3::kMaxMvCols ? ncols - c0 : x3::kMaxMvCols;
        if (xf) j.xf = xf + (size_t) c0 * m.k, j.xf_cs = (size_t) m.k;
        else j.xq = (const char*) xq + (size_t) c0 * (m.k / 32) * 36, j.xq_cs = (size_t) (m.k / 32) * 36;
        j.y = y + (size_t) c0 * m.n, j.y_cs = (size_t) m.n;
        if (!x3::mv(&j, 1, s)) throw std::runtime_error("exl3: mv failed (a stream without exl3n::prepare inside a capture?)");
    }
}
}  // namespace

void prepare(void* stream) {
    if (!x3::prepare((cudaStream_t) stream)) throw std::runtime_error("exl3: per-stream scratch did not allocate");
}
void prepare_pool(int n) {
    if (!x3::prepare_pool(n)) throw std::runtime_error("exl3: spare scratches did not allocate");
}
void mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    run(mat_of(t, w, n_in, n_out), nullptr, x_q8_1, y, ncols, (cudaStream_t) stream);
}
void mmvq_pair(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1,
               const void* x_q8_1, int n_in, int ncols, void* stream) {
    const x3::Mat m0 = mat_of(t0, w0, n_in, n_out0), m1 = mat_of(t1, w1, n_in, n_out1);
    // in runs of kMaxMvCols activations (each column's bits do not depend on the others)
    for (int c0 = 0; c0 < ncols; c0 += x3::kMaxMvCols) {
        x3::MvJob j[2];
        const int nc = ncols - c0 < x3::kMaxMvCols ? ncols - c0 : x3::kMaxMvCols;
        for (int p = 0; p < 2; ++p) {
            const x3::Mat& m = p == 0 ? m0 : m1;
            j[p].m = &m;
            j[p].ncol = nc;
            j[p].xq = (const char*) x_q8_1 + (size_t) c0 * (m.k / 32) * 36, j[p].xq_cs = (size_t) (m.k / 32) * 36;
            j[p].y = (p == 0 ? y0 : y1) + (size_t) c0 * m.n, j[p].y_cs = (size_t) m.n;
        }
        if (!x3::mv(j, 2, (cudaStream_t) stream))
            throw std::runtime_error("exl3: mv failed (a stream without exl3n::prepare inside a capture?)");
    }
}
void gemv_f32(int t, const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    run(mat_of(t, w, n_in, n_out), x, nullptr, y, ncols, (cudaStream_t) stream);
}
void dequant_rows(int t, const void* w, uint16_t* dst, bool bf16, int n_in, int n_out, int r0, int nr, void* stream) {
    const x3::Mat m = x3::view(mat_of(t, w, n_in, n_out), r0, nr);
    x3::reconstruct_rows(m, dst, bf16, (cudaStream_t) stream);
}
void grouped(int t, const size_t (&suh)[3], const size_t (&svh)[3], const size_t (&tr)[3], int n_embd, int n_ff,
             const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
             const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
             int64_t grid_groups, const void* x_q8_1, float* g, float* u, float* out, void* stream) {
    x3::GrpArgs a;
    a.grp_ptr = grp_ptr, a.grp_start = grp_start, a.n_groups = n_groups, a.ent_dst = ent_dst, a.ent_tok = ent_tok;
    a.xq = x_q8_1, a.g = g, a.u = u, a.out = out;
    for (int r = 0; r < 3; ++r) {
        a.lay.suh[r] = suh[r], a.lay.svh[r] = svh[r], a.lay.trellis[r] = tr[r];
        a.lay.K[r] = code_of(t);
    }
    a.lay.cb = 2;
    a.cap_groups = cap_groups, a.cap_entries = cap_entries, a.grid_groups = grid_groups;
    a.n_embd = n_embd, a.n_ff = n_ff;
    if (!x3::grp_experts(a, (cudaStream_t) stream)) throw std::runtime_error("exl3: grouped experts failed");
}
void persistent_experts(int t, const size_t (&suh)[3], const size_t (&svh)[3], const size_t (&tr)[3], int n_embd, int n_ff,
                        const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const int32_t* ent_tok, const void* x_q8_1, float* h, float* out,
                        unsigned int* sync, void* stream) {
    x3::PersistArgs a;
    a.grp_ptr = grp_ptr, a.grp_start = grp_start, a.n_groups = n_groups, a.ent_dst = ent_dst, a.ent_tok = ent_tok;
    a.xq = x_q8_1, a.h = h, a.out = out, a.sync = sync;
    for (int r = 0; r < 3; ++r) a.suh[r] = suh[r], a.svh[r] = svh[r], a.tr[r] = tr[r];
    a.n_embd = n_embd, a.n_ff = n_ff;
    if (!x3::persist_experts(a, code_of(t), 2, (cudaStream_t) stream)) throw std::runtime_error("exl3: persistent experts failed");
}
void dequant_expert_f16(int t, const size_t (&suh)[3], const size_t (&svh)[3], const size_t (&tr)[3], const void* blob,
                        int n_embd, int n_ff, uint16_t* gu16, uint16_t* d16, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    auto part = [&](int r, int k, int n) {
        x3::Mat m;
        m.trellis = (const uint32_t*) ((const char*) blob + tr[r]);
        m.suh = (const uint16_t*) ((const char*) blob + suh[r]);
        m.svh = (const uint16_t*) ((const char*) blob + svh[r]);
        m.k = k, m.n = n, m.K = code_of(t), m.cb = 2;
        return m;
    };
    // gate and up into a scratch each, then interleaved row by row (a strided copy)
    static thread_local uint16_t* tmp = nullptr;
    static thread_local size_t tmp_n = 0;
    const size_t need = (size_t) n_ff * n_embd;
    if (tmp_n < need) {
        if (tmp) cudaFree(tmp);
        if (cudaMalloc(&tmp, need * 2) != cudaSuccess) throw std::runtime_error("exl3: expert scratch");
        tmp_n = need;
    }
    const size_t row = (size_t) n_embd * 2;
    for (int r = 0; r < 2; ++r) {
        x3::reconstruct_rows(part(r, n_embd, n_ff), tmp, false, s);
        if (cudaMemcpy2DAsync((char*) gu16 + (size_t) r * row, 2 * row, tmp, row, row, (size_t) n_ff,
                              cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            throw std::runtime_error("exl3: interleave copy");
    }
    x3::reconstruct_rows(part(2, n_ff, n_embd), d16, false, s);
}
void dequant_rows_any(const void* w, uint16_t* dst, bool bf16, int64_t r0, int64_t nr, int64_t n_in, void* stream) {
    int t = 0, k = 0, n = 0;
    if (!blob_shape(w, t, k, n) || k != n_in || r0 < 0 || nr <= 0 || r0 + nr > n)
        throw std::invalid_argument("exl3: dequant of an unregistered blob or rows outside it");
    if (r0 % 128 == 0 && (nr % 128 == 0 || r0 + nr == n)) {
        dequant_rows(t, w, dst, bf16, k, n, (int) r0, (int) nr, stream);
        return;
    }
    // an unaligned range: each 128-row block decoded whole into a scratch and the wanted rows copied out
    static thread_local uint16_t* tmp = nullptr;
    static thread_local size_t tmp_n = 0;
    if (tmp_n < (size_t) 128 * k) {
        if (tmp) cudaFree(tmp);
        if (cudaMalloc(&tmp, (size_t) 128 * k * 2) != cudaSuccess) throw std::runtime_error("exl3: scratch");
        tmp_n = (size_t) 128 * k;
    }
    for (int64_t b = r0 / 128 * 128; b < r0 + nr; b += 128) {
        dequant_rows(t, w, tmp, bf16, k, n, (int) b, 128, stream);
        const int64_t a = b > r0 ? b : r0, e = (b + 128 < r0 + nr) ? b + 128 : r0 + nr;
        cudaMemcpyAsync(dst + (a - r0) * k, tmp + (a - b) * k, (size_t) (e - a) * k * 2, cudaMemcpyDeviceToDevice,
                        (cudaStream_t) stream);
    }
}
#else
bool enabled() { return false; }
const char* why_not() {
#if defined(BASALT_USE_HIP) || defined(__HIPCC__)
    return "EXL3 is not validated on this backend (HIP)";
#else
    return "this engine was built without EXL3 (cmake -DBASALT_EXL3=ON)";
#endif
}
void prepare(void*) {}
void prepare_pool(int) {}
void mmvq(int, const void*, const void*, float*, int, int, int, void*) { throw std::runtime_error(why_not()); }
void mmvq_pair(int, const void*, float*, int, int, const void*, float*, int, const void*, int, int,
               void*) { throw std::runtime_error(why_not()); }
void gemv_f32(int, const void*, const float*, float*, int, int, int, void*) { throw std::runtime_error(why_not()); }
void dequant_rows(int, const void*, uint16_t*, bool, int, int, int, int, void*) { throw std::runtime_error(why_not()); }
void dequant_rows_any(const void*, uint16_t*, bool, int64_t, int64_t, int64_t, void*) { throw std::runtime_error(why_not()); }
void persistent_experts(int, const size_t (&)[3], const size_t (&)[3], const size_t (&)[3], int, int,
                        const unsigned long long*, const int32_t*, const int32_t*, const int32_t*, const int32_t*,
                        const void*, float*, float*, unsigned int*, void*) { throw std::runtime_error(why_not()); }
void dequant_expert_f16(int, const size_t (&)[3], const size_t (&)[3], const size_t (&)[3], const void*, int, int,
                        uint16_t*, uint16_t*, void*) { throw std::runtime_error(why_not()); }
void grouped(int, const size_t (&)[3], const size_t (&)[3], const size_t (&)[3], int, int, const unsigned long long*,
             const int32_t*, const int32_t*, const int32_t*, const int32_t*, int64_t, int64_t, int64_t, const void*,
             float*, float*, float*, void*) { throw std::runtime_error(why_not()); }
#endif

}  // namespace basalt::kernels::exl3n
