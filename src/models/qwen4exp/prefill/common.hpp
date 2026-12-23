#pragma once

#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include <algorithm>
#include <chrono>
#include <string>

namespace basalt::prefill::detail {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
// The active shape's widths (models/qwen4exp/shape.hpp), read at run time: `sync_dims` copies them in at the prompt path's
// entries (init, bytes_needed, layout_fits), before anything here reads them.
struct Dims {
    int64_t N, D, LR, K, NE, FF, C, ZV, HV;   // FF: the experts' (and the shared expert's) width
    constexpr explicit Dims(const basalt::models::qwen4exp::Shape& s)
        : N(s.embd), D(4 * s.embd), LR(s.lr), K(s.k), NE(s.ne), FF(s.ff), C(s.conv()), ZV(s.value()), HV(s.gdn_v) {}
};
inline Dims g_dims{basalt::models::qwen4exp::kFlash};
inline void sync_dims() { g_dims = Dims(basalt::models::qwen4exp::active_shape()); }
inline const int64_t &N = g_dims.N, &D = g_dims.D, &LR = g_dims.LR, &K = g_dims.K, &NE = g_dims.NE, &FF = g_dims.FF,
                     &C = g_dims.C, &ZV = g_dims.ZV, &HV = g_dims.HV;
constexpr int64_t HC = 4;
// staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) basalt::kernels::cpu::expert_layout().max_blob; }
// host->device expert staging ring of a chunk below stream_all_min(): two groups of MMQ_GROUP experts, so a slot is
// copied into again only once the group that read it has run
constexpr int STAGE = 32;
// Such a chunk also holds, per layer parity, slots for the next layer's experts copied ahead of its routing, after the
// STAGE slots: about as many as the link moves while a layer's attention half runs, which grows with the chunk.
constexpr int kAheadSlots = 64;
inline int ahead_slots(size_t T) { return (int) std::min<size_t>(kAheadSlots, T / 32); }
// From the chunk size stream_all_min() on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly every expert is routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 512;           // the arrays; the ring itself is ring_slots()
// The chunk size from which every expert streams: below it only the routed experts are staged.  Staging every
// non-resident expert costs the same whatever the chunk, so it pays only once most of them are routed anyway.
extern int64_t g_stream_all_min;
inline int64_t stream_all_min() { return g_stream_all_min; }
// The streamed ring's slots (one whole expert blob each, the same for every pack).  g_ring_depth caps the depth the
// next layout is laid out with (a prompt read beside decoding slots lends fewer cache slots with a shallower ring).
constexpr int kPrefillRing = 256;
// From kDeepRingTokens tokens on, a layer's attention half outlasts the copies a kPrefillRing-slot ring holds: the copy
// engine stops until the layer's experts start, and their walk then waits for the layer's last copies.  Such a chunk
// streams through a deeper ring (its slots come out of the same loan).
constexpr int kPrefillRingDeep = 384;
constexpr int64_t kDeepRingTokens = 16384;
extern int g_ring_depth;
// Prefill::set_layer_major: the tokens a layer-major group holds (0: chunk by chunk).  Such a read streams each layer's
// experts through a ring of RING_MAX slots, one per expert, so the group's later chunks find them in place.
extern int64_t g_layer_major_tokens;
bool fused_ring();
// (a prompt peer's streamed share and the fused kernels' batches follow the ring's size: those keep 256)
inline int ring_slots(size_t T) {
    if ((int64_t) T < stream_all_min()) return std::min(g_ring_depth, STAGE + 2 * ahead_slots(T));
    if (g_layer_major_tokens > 0) return std::min(g_ring_depth, RING_MAX);
    const bool deep = (int64_t) T >= kDeepRingTokens && !fused_ring();
    return std::min(g_ring_depth, deep ? kPrefillRingDeep : kPrefillRing);
}
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void up_mix(Gemm& gm, const uint16_t* w_up, basalt::kernels::W16 fmt, const uint16_t* lo16, float* gated, const float* R,
            const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
            void* stream);
const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err);
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0);
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ld = 0);
/// bf16_proj for a weight of either 16-bit format: an F16 weight multiplies x_h (the rows' F16 image), a BF16 one x_bf.
bool w16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* x_h, const uint16_t* x_bf, float* Y, int64_t T,
              const std::string& name, std::string& err, int64_t ldy = 0);
// A dense projection as the pack stores its weight: the native GGUF blocks read the F16 rows `x16`; a BF16 tensor (a pack
// that keeps the checkpoint's BF16) reads the BF16 rows `xbf`.
bool dense_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* x16, const uint16_t* xbf, float* Y, int64_t T,
                const std::string& name, std::string& err);
// The same for a projection whose input exists only as F16 rows (T rows of n_in): a BF16 weight narrows them to BF16 in
// place first.
bool dense_proj_h(Gemm& gm, const core::WeightRef* w, uint16_t* x16, int64_t n_in, float* Y, int64_t T,
                  const std::string& name, std::string& err, void* stream);
extern double g_pinned_share;
}  // namespace basalt::prefill::detail
