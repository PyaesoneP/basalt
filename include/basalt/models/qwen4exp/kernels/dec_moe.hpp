// include/basalt/models/qwen4exp/kernels/dec_moe.hpp - the verify window's MoE tail without host handshakes (DEC_MOE=1).
//
// Per layer: one route kernel sorts the routed entries into their tiers from the device residency table (the card's VRAM
// tier, the CPU pool, and the staged share of the CPU's misses), builds the card's grouped plan, quantizes the FFN input,
// publishes what the CPU pool needs to mapped host memory and rings it.  The host loop serves the pool.  The card computes
// its own entries right away and waits for the pool only when the layer has entries there; the combine reads every row
// from where its tier left it.
//
// Every row is computed by the same arithmetic as the grouped kernels it replaces (native_expert_grouped), so a
// tier gives the same bits as before.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

constexpr int kDmCap = 128;          ///< entries per window: kVerifyMaxT tokens x top-10 fit

/// One ring (layer) as the route kernel publishes it to mapped memory.
struct DmRing {
    int32_t n_tok = 0, layer = 0, n_vram = 0, n_cpu = 0;
    int32_t ids[kDmCap] = {};
    int32_t kind[kDmCap] = {};       ///< 0: the VRAM tier, 1: the staged share, -1: the CPU pool
    float w[kDmCap] = {};            ///< each entry's routing weight (DmRouteArgs::w; 0 when it is not given)
};

/// The card's grouped plan (native_expert_grouped's lists) and every entry's tier, on the device.
struct DmPlan {
    int32_t counts[3];               ///< [0] VRAM groups, [1] VRAM entries, [2] CPU entries
    int32_t start[kDmCap + 1];
    int32_t dst[kDmCap];
    int32_t tok[kDmCap];
    int32_t kind[kDmCap];            ///< 0 the VRAM tier, 1 the staged share, -1 the CPU pool
    unsigned long long ptr[kDmCap];
    /// the staged share (kind 1): CPU misses the card copies from host RAM into staging and computes; its own lists
    int32_t scounts[2];              ///< [0] groups, [1] entries
    int32_t sstart[kDmCap + 1];
    int32_t sdst[kDmCap];
    int32_t stok[kDmCap];
    unsigned long long sptr[kDmCap]; ///< each group's blob in staging
};

/// Staged groups a layer takes at most (the staging slots).
constexpr int kDmStageMax = 16;

struct DmRouteArgs {
    const int32_t* ids = nullptr;    ///< device: n_tok * k routed experts
    const float* w = nullptr;        ///< device: their routing weights, copied to the ring (null: none)
    const float* x = nullptr;        ///< device: n_tok * n_embd FFN input
    int n_tok = 0, k = 0, n_embd = 0, n_expert = 0, layer = 0;
    const int32_t* res0 = nullptr;   ///< this layer's residency row (slot or -1)
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;   ///< per-slot offsets (null: slot * blob)
    long long blob = 0;
    DmPlan* plan = nullptr;          ///< device
    void* xq = nullptr;              ///< device: n_tok q8_1 rows (block_q8_1, n_embd / 32 per row)
    float* xf = nullptr;             ///< device: n_tok float rows (n_embd each) of the FFN input, written with the plan; null: none
    DmRing* ring_m = nullptr;        ///< mapped: this ring's header
    float* x_m = nullptr;            ///< mapped: this ring's FFN input (written when the CPU has entries)
    void* xq_m = nullptr;            ///< mapped: this ring's q8_1 rows (written with `rows`)
    bool rows = false;               ///< publish the q8_1 rows in every ring (the CPU pool's warm-up predicts from them)
    uint32_t* host_seq_m = nullptr;  ///< mapped doorbell: the ring is stored once everything above has landed
    uint32_t ring = 0;
    unsigned int* ctr = nullptr;     ///< device: arrival counter, monotonic across launches
    unsigned int ctr_base = 0;       ///< arrivals before this launch (ring - 1) * blocks
    /// 0: all of the below; 1: only the card's plan and the device q8_1 rows (no mapped writes, no doorbell); 2: only
    /// the ring (header, mapped rows through `xq_pub`, doorbell), e.g. on a side stream beside a mode-1 launch
    int mode = 0;
    void* xq_pub = nullptr;          ///< device scratch like xq (mode 2)
    const uint16_t* sh_gw = nullptr; ///< device: the shared expert's BF16 gate row (n_embd), or null
    float* sh_part = nullptr;        ///< device: its gate's partial sums, n_embd / 256 per token in order
    unsigned long long* stats = nullptr;   ///< DM_WAIT_STATS (kDmStatWords, device) or null: the doorbell's time
    bool kinds = false;              ///< mode 2: also every entry's tier into plan->kind and counts[2]
    /// DEC_GLUE & 2 after a read that counts its progress (HcFusedArgs::pub_ctr, three device words): the ring's block
    /// starts before the read ends, copies every token's FFN input rows once pub_ctr[2] is set, the q8_1 rows once
    /// pub_ctr[0] holds pub_target, routes once pub_ctr[1] is set and rings the host; it zeroes the words
    /// for the layer's next window
    unsigned int* pub_ctr = nullptr;
    unsigned int pub_target = 0;
    /// the staged share: this layer's [n_expert] host-RAM blob address (device alias) or 0,
    /// and per count of the layer's distinct CPU misses the staged ones (kDmCap + 1 entries, device); null: none
    const unsigned long long* stage_src = nullptr;
    const int32_t* stage_k = nullptr;
};
/// Blocks dec_moe_route launches for `n_tok` rows (the arrival counter advances by this much).
int dec_moe_route_blocks(int n_tok, int n_embd);
void dec_moe_route(const DmRouteArgs& a, void* stream);
/// The staged share of one layer: the same split the ring's kinds make (a.stage_src, a.stage_k, a.res0, a.ids),
/// the staged blobs copied from host RAM into `staging` (slot q at q * stride, whole 128-byte lines, the blob at its
/// source's offset within its first line), and their groups into a.plan's staged lists.
void dec_moe_stage(const DmRouteArgs& a, uint8_t* staging, int64_t stride, int64_t blob_bytes, int blocks, void* stream);
/// Bytes a staging slot needs for blobs of `blob_bytes`: whole 128-byte lines from an address 16-byte aligned.
inline int64_t dec_moe_stage_stride(int64_t blob_bytes) { return (blob_bytes + 127 + 127) / 128 * 128; }

/// DEC_GLUE & 1: the card's grouped gate/up, SwiGLU and down launches (native_expert_grouped's DEC_GU2=2
/// chain, the same bits) with the route's VRAM plan built inside the gate/up launch: every block groups the entries
/// itself (dm_route_kernel's grouping) from `ids` and `ptab`, block (0, 0) also writes the plan's VRAM part for the
/// later launches before it lets them start.  The q8_1 rows come from the hc read (HcFusedArgs::xq); the tiers'
/// kinds from a mode-2 route launch with `kinds`.  A programmatic dependent of the hc read.
struct DmGlueArgs {
    const int32_t* ids = nullptr;                ///< device: n_tok * k routed experts
    const unsigned long long* ptab = nullptr;    ///< device: this layer's [n_expert] blob address or 0
    int n_tok = 0, k = 0, n_expert = 0;
    DmPlan* plan = nullptr;
    const void* xq = nullptr;                    ///< device: n_tok q8_1 rows
    /// DEC_GLUE & 2: one more block does the ring's work (`ring`, mode 2 with kinds; the mapped q8_1 rows
    /// copied from xq) instead of a route launch
    bool ring_on = false;
    DmRouteArgs ring;
    /// device: the layer's landed word and the word it must reach (null: no wait).  An adaptive round's copies into
    /// the slots are queued in layer order, each layer's followed by a 4-byte copy of the round's number into its word,
    /// so the gate/up blocks read no blob of a round still landing.
    const unsigned int* landed = nullptr;
    const unsigned int* landed_need = nullptr;
    const unsigned int* landed_stop = nullptr;   ///< mapped: UINT32_MAX ends the wait (a released window)
};
/// One tier's grouped lists on the device (the route's plan, or its staged share): group g's blob is ptr[g] and its entries
/// are [start[g], start[g + 1]), each with its output row dst[e] and token tok[e]; *n_groups counts the groups.
struct DmTailLists {
    const unsigned long long* ptr;
    const int32_t* start;
    const int32_t* n_groups;
    const int32_t* dst;
    const int32_t* tok;
};
/// Whether the device-planned tail's own kernels (dec_moe_tail.cuh) cover a layer: FP8 block-128 experts of the Qwen4-35B-A3B
/// shape (n_embd 2048, n_ff 512), or EXL3 experts with one type for the three projections (n_embd, n_ff multiples of 128).
bool dec_moe_tail_formats_ok(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1);
/// The FP8 experts of the device-planned tail: h ([cap][n_ff] floats) takes the SwiGLU rows, out the down rows at each
/// entry's dst; xf: the FFN input's float rows.
void dec_moe_fp8_tail(const DmTailLists& l, const float* xf, float* h, float* out, int n_embd, int n_ff, int cap,
                      void* stream);
/// The EXL3 experts of the device-planned tail, as one persistent launch (the same contract; xq: the route's q8_1 rows; sync:
/// the tail's counter words, zero on entry).
void dec_moe_exl3_tail(const DmTailLists& l, const NativeExpertLayout& L, const void* xq, float* h, float* out,
                       unsigned int* sync, void* stream);

/// Whether dec_moe_glue covers L (the DEC_GU2=2 chain's formats and settings).
bool dec_moe_glue_ok(const NativeExpertLayout& L);
/// `scratch` / `out` / `cap` as native_expert_grouped's (entries cap, rows into out at the entry's index).
void dec_moe_glue(const NativeExpertLayout& L, const DmGlueArgs& a, void* scratch, float* out, int cap, void* stream);

/// Whether the device-planned tail covers this layer's GGUF expert formats (`up_type`: the up rows' type, -1 for gu_type's).
bool dec_moe_formats_ok(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type = -1);
/// DM_WAIT_STATS: the times of the doorbell, the card's own work done and the CPU pool landed (the card's clock), summed per
/// layer.  Words: [0, 3) the layer's times; kDmStatLayer + kDmStatPerLayer l + j for layer l: j 0 layers, 1 ns waited for
/// the pool past the card's own work, 2 ns from the doorbell to that work done, 3 layers with CPU entries; then per
/// CPU-entry count.
constexpr int kDmStatLayer = 8, kDmStatLayers = 64, kDmStatPerLayer = 4;
constexpr int kDmStatCpu = kDmStatLayer + kDmStatPerLayer * kDmStatLayers;   ///< + 2 min(CPU entries, 7): layers, ns to landed
constexpr int kDmStatWords = kDmStatCpu + 16;
/// A total, the wait per layer and the landing time per CPU-entry count from the counters (host copy).
std::string dec_moe_stats_text(const unsigned long long* w, double windows);

/// The card's spin until the CPU pool's rows have landed, for a layer with CPU entries (the combine waits by itself; this
/// one is for the wait counters).  `trigger`: the next launch (a programmatic dependent) may start while this one waits.
void dec_moe_wait(const DmPlan* plan, const volatile uint32_t* host_flag_m, uint32_t ring, void* stream,
                  unsigned long long* stats = nullptr, int layer = 0, bool trigger = false);

/// The layer's FFN output: entry i's row from its tier (the card's `parts` or the CPU pool's mapped rows, entry i at row i
/// of each), summed with the router weights in native_moe_combine_multi's order, plus `shared`.  Built with
/// native_moe.cu's math.  n_embd a multiple of 4, at most 10 experts a token.
/// `cpu_done`: when the layer has CPU entries one of the launch's threads waits for cpu_done >= ring and passes the ring on
/// through `cpu_seen` (one device word, zeroed once: it steps through each window's rings in order, holding the ring with
/// its top bit set while that thread waits) to the others.  Null: a programmatic dependent of a dec_moe_wait launched with
/// `trigger`, which waited for the pool.
/// `shared_gate` ([n_tok], or null): `shared` is the shared expert before its per-token gate, and the combine applies
/// it as shared_expert_multi does (one IEEE product per value) before the add.
/// `late`: the next kernel is let in only once the rows waited for are in, not at the start, so its blocks do not hold
/// the SMs while the CPU computes (the read-ahead's approximate pass runs then).
void dec_moe_combine(const float* parts, const float* cpu_rows_m, const DmPlan* plan, const float* weights,
                     const float* shared, float* output, int64_t n_embd, int64_t k, int n_tok, uint32_t ring, void* stream,
                     const volatile uint32_t* cpu_done = nullptr, unsigned int* cpu_seen = nullptr,
                     const float* shared_gate = nullptr, bool late = false);

}  // namespace basalt::kernels
