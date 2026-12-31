// src/models/mistral5/next/data/weights.hpp - the addresses of a loaded model's weights.
#pragma once

#include "models/mistral5/next/data/spec.hpp"

#include <string>
#include <vector>

namespace basalt::mistral5 {

/// An MXFP8 matrix [rows][cols] on the card.
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, cols = 0;
};
/// A BF16 matrix [rows][cols] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, cols = 0;
    uint64_t bytes() const { return (uint64_t) (rows * cols) * 2; }
};
/// How a sublayer reads the residual streams and writes back to them: kStreams logits each.
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};
struct AttentionWeights {
    Mx8 qkv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection, then its head weights, then zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_bias = nullptr, *k_norm = nullptr, *k_bias = nullptr;
};
struct DeltaProductWeights {
    Bf16 in, out, betas;   ///< betas: the decay inputs (heads), then the steps' (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct ExpertWeights {
    int layer = -1;   ///< among the expert layers (-1: the block has none)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *latent_norm = nullptr;
    Bf16 router, down, up;   ///< the router, into the experts' latent width and back
    Mx8 shared_up, shared_down;
};
struct BlockWeights {
    Block block;
    const float *mixer_norm = nullptr, *ff_norm = nullptr;
    Ports mixer, ff;
    DeltaProductWeights gdp;
    AttentionWeights attn;
    Mx8 up, down;   ///< a dense MLP block's
    ExpertWeights moe;
};
/// The drafter: its input projection of [embedding | state], an attention, the experts and its norm before the head.
struct DraftWeights {
    const float *embed_norm = nullptr, *state_norm = nullptr, *norm = nullptr, *mixer_norm = nullptr, *ff_norm = nullptr;
    Mx8 in;
    AttentionWeights attn;
    ExpertWeights moe;
};
struct Weights {
    const uint16_t* embedding = nullptr;   ///< in page-locked RAM the card reads
    Bf16 head;
    const float *readout = nullptr, *final_norm = nullptr;
    std::vector<BlockWeights> blocks;
    DraftWeights draft;
};

/// A tensor the model needs and where it goes.
struct Placed {
    std::string name;
    Format format = Format::F32;
    int64_t rows = 0, cols = 0;
    void* to = nullptr;
    bool in_ram = false;
};
struct WeightPlan {
    Weights at;
    std::vector<Placed> tensors;
};

}  // namespace basalt::mistral5
