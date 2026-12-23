#pragma once

#include "basalt/kernels/bf16_gemv.hpp"

#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

namespace basalt::core::verify_detail {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

inline bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline basalt::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    return s;
}

inline const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

inline bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively";
        return false;
    }
    return true;
}

// The commit graph is two launches, its GDN part from 32 persistent blocks so it trickles beside the draft instead of
// filling the card
constexpr int kCommitBlocks = 32;
extern bool g_commit_async;
void note_fallback(const char* what, int a, int b);
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s);
// y[t, o] = sum_i W[o, i] x[t, i] over the window's n rows: W the pack's BF16 tensor (n_out rows of n_in), x fp32 rows
// (stride ldx), y fp32 rows (stride ldy). Up to 8 rows per launch; each row's bits are the single-row kernel's.
bool bf16_rows(const WeightRef* w, const float* x, int64_t ldx, float* y, int64_t ldy, int64_t n_in, int64_t n_out,
               int n, void* s, std::string& err);
bool bf16_rows_raw(const uint16_t* w, basalt::kernels::W16 fmt, const float* x, int64_t ldx, float* y, int64_t ldy,
                   int64_t n_in, int64_t n_out, int n, void* s, std::string& err);
double card_bandwidth(int dev);
// The window's shared expert on the pack's BF16 projections, fp32 rows (record_layer.cpp): out = sigmoid(x . w_gate)
// * down(silu(x Wg) * (x Wu)); `gate` and `up` are scratch [n][FF], `gate_dot` [n].
bool shared_window(int n, const float* xm, const WeightRef* wsg, const WeightRef* wsu, const WeightRef* wsd,
                   const WeightRef* wgi, float* gate, float* up, float* gate_dot, float* out, int64_t N, int64_t FF,
                   void* s, std::string& err);

}  // namespace basalt::core::verify_detail
