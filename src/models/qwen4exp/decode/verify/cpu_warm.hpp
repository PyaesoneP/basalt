#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <atomic>
#include <vector>

namespace basalt::core {

// The CPU tier's cache warm-up.  After layer l's doorbell the parked pool workers score layer l + 1's router on layer
// l's FFN input (the ring's q8_1 rows; the router in 4-bit with one scale per 32 values, a prediction only: half the
// bytes of an 8-bit copy, so the scoring leaves more of the gap to the read), take every token's top k, rank the
// predicted experts only the CPU holds by their summed weight, and read the likeliest one already in RAM
// (`ExpertSource::warm_blob`) into their caches.  The next batch stops the work; the experts are computed as before.
struct CpuWarm {
    std::vector<uint8_t> rq;  ///< [n_layers][n_expert][n_embd / 2]: per 32 values, value i in the low nibble of byte i
                              ///< and value i + 16 in its high nibble, each the code plus 8
    std::vector<float> rs;    ///< [n_layers][n_expert][n_embd / 32]
    int n_layers = 0, n_expert = 0, n_embd = 0, k = 0;
    std::vector<size_t> bytes, down_off;   ///< per layer: a blob's bytes, where its down rows start
    ExpertSource* src = nullptr;
    // the job in flight
    int layer = 0, n_tok = 0;
    const uint8_t* xq = nullptr;                      ///< the ring's q8_1 rows, tokens back to back
    const int32_t* res = nullptr;                     ///< the layer's residency
    std::vector<float> logits;                        ///< [kVerifyMaxT][n_expert]
    alignas(64) std::atomic<int> arrive{0};
    alignas(64) std::atomic<int> ready{0};
    const uint8_t* blob = nullptr;                    ///< the expert to read, or null
    std::atomic<uint64_t> sink{0};
};

namespace verify_detail {
void warm_job(void* ctx, int w, int W, const std::atomic<bool>& stop);
/// A warm-up over every layer of `lay` with the router codes `q`, `scale` (router_codes), the source's blobs and top `k`.
CpuWarm* make_cpu_warm(const basalt::kernels::cpu::ExpertLayout& lay, const ModelGeometry& g, int k, ExpertSource* src,
                       std::vector<uint8_t>&& q, std::vector<float>&& scale);
/// Every layer's 16-bit router [n_expert x n_embd] as 4-bit codes in CpuWarm's layout; false when a layer's router is not
/// such a table.
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<uint8_t>& q, std::vector<float>& scale);
}

}  // namespace basalt::core
