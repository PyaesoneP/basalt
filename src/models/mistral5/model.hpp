// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (the qscale products MXFP8 as
// released, the DeltaProduct projections, the head, the router, the latent projections and the small products BF16), the
// token embedding in mapped host memory, the routed experts (MXFP4 as released) where Experts places them.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/program/options.hpp"
#include "models/mistral5/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class LoadPlan;
}

namespace basalt::models::mistral5 {

class Experts;

constexpr int64_t kDefaultContext = 32768;
/// MTP drafts after an anchor at most (the pack's depth caps it).
constexpr int kMaxDrafts = 3;
/// The VRAM the start leaves free beside the weights, the session and the expert slots, unless --vram-reserve-mib.
constexpr int kReserveMib = 700;

/// An MXFP8 matrix (type 46, block_mxfp8: 4 UE8M0 scales + 128 E4M3 codes a 128 values) [rows][K] on the card.
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A BF16 matrix [rows][K] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A block's port on the residual streams: its read logits, its write logits and its retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Mx8 qkv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Bf16 in, out;   ///< BF16 as the reference runs them
    Bf16 ab;        ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (Experts' index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx8 sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx8 up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the
/// routed and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Mx8 eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

class Experts;

class Mistral5Model {
public:
    Mistral5Model();
    ~Mistral5Model();
    Mistral5Model(const Mistral5Model&) = delete;
    Mistral5Model& operator=(const Mistral5Model&) = delete;

    /// Opens the pack, places the dense weights and the embedding, sizes the context and sets up the experts. False with
    /// `err`; `refused` says the settings (not the machine or the file) were at fault.
    bool load(const program::CommonOptions& o, std::string& err, bool& refused);

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights* mtp() const { return mtp_ ? &mtp_w_ : nullptr; }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    const Bf16& head() const { return head_; }
    uint64_t head_bytes() const { return (uint64_t) head_.rows * (uint64_t) head_.K * 2; }
    /// The head's card memory, for buffers used only while it is lent.
    uint8_t* head_memory() const { return reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(head_.w)); }
    /// Its weights are gone from here until head_ready reads them back from the pack.
    void lend_head() { head_lent_ = true; }
    bool head_lent() const { return head_lent_; }
    /// The head read back from the pack when it is lent (the card's work in its memory must be done). False with `err`.
    bool head_ready(std::string& err);
    const float* readout() const { return readout_; }
    const float* output_norm() const { return output_norm_; }
    KvFmt kv_fmt() const { return kv_; }
    int device() const { return device_; }
    int64_t context() const { return ctx_; }
    /// The positions whose attention rows are on the card (--kv-resident; the whole context without it): the others'
    /// are in page-locked RAM.
    int64_t kv_card_rows() const { return kv_card_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    Experts* experts() const { return experts_.get(); }
    uint64_t weight_bytes() const { return weight_bytes_; }
    const program::CommonOptions& options() const { return *o_; }

private:
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes);

    const program::CommonOptions* o_ = nullptr;
    Pack pack_;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_w_;
    bool mtp_ = false;
    int drafts_ = 0;
    std::vector<void*> dev_;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Bf16 head_;
    bool head_lent_ = false;
    float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int64_t kv_card_ = kDefaultContext;
    std::unique_ptr<Experts> experts_;
    float* expert_rows_ = nullptr;   // mapped [kMoePairs][n_latent]: the CPU's pairs
};

/// The device bytes a session takes for `context` positions beside the weights: its caches (the attention rows of the
/// first `card_rows` positions), its states and its scratch.
uint64_t session_bytes(const Geometry& g, int64_t context, int64_t card_rows, KvFmt kv, bool mtp);

}  // namespace basalt::models::mistral5
