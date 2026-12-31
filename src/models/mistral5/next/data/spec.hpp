// src/models/mistral5/next/data/spec.hpp - what a Mistral 5 pack says about its model.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::mistral5 {

using namespace basalt::models::mistral5;   // the kernels and their shapes

enum class Mixer : uint8_t { DeltaProduct, Attention, None };

/// One block of the forward: a mixer, with the experts its row of the pattern gives it, or a dense MLP (Mixer::None).
struct Block {
    int name = 0;     ///< the pack names its tensors blk.<name>.*
    Mixer mixer = Mixer::None;
    int state = -1;   ///< its index among the DeltaProduct layers, or among the attention layers
    int moe = -1;     ///< its index among the expert layers (-1: none)
};

struct Spec {
    std::vector<Block> blocks;
    int gdp_layers = 0, attn_layers = 0, moe_layers = 0;
    int width = 0, ff = 0, vocab = 0;
    int64_t context = 0;
    float eps = 0, max_forget = 0;
    int heads = 0, head_dim = 0, idx_heads = 0, idx_dim = 0, top_k = 0;   ///< the attention and its indexer
    float idx_eps = 0;
    GdpShape gdp;
    int experts = 0, used = 0, expert_ff = 0, latent = 0;
    float route_scale = 0, clamp = 0;
    uint64_t blob_bytes = 0;   ///< one expert: its up half, then its down half, in MXFP4 blocks
    int mtp_layers = 0, mtp_depth = 0;
    struct Vision {
        int layers = 0, width = 0, ff = 0, heads = 0, patch = 0, image = 0, merge = 0;   ///< layers 0: no tower
        float theta = 0;
        int row_token = 0, break_token = 0, end_token = 0;
    } vision;

    int64_t q_cols() const { return (int64_t) heads * head_dim; }
    int64_t gdp_betas() const { return (int64_t) gdp.heads * (1 + gdp.n); }
    int64_t gdp_state() const { return (int64_t) gdp.heads * kGdpV * kGdpK; }           ///< floats a layer
    int64_t gdp_tail() const { return (int64_t) (gdp.conv - 1) * gdp.conv_cols(); }     ///< the convolution's, a layer
    int expert_layers() const { return moe_layers + (mtp_layers > 0 ? 1 : 0); }
};

enum class Format : int { F32 = 0, Bf16 = 30, Mxfp4 = 39, Mxfp8 = 46 };   ///< the pack's type ids

struct Tensor {
    int type = 0;
    std::vector<uint64_t> shape;        ///< innermost first
    uint64_t offset = 0, bytes = 0;     ///< in the file
};

/// `error` says why the file is not a pack this engine runs; the rest then means nothing.
struct Pack {
    Spec spec;
    std::map<std::string, Tensor> tensors;
    std::string error;
};

}  // namespace basalt::mistral5
