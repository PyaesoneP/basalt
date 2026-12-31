// src/models/qwen4exp/next/data/weights.hpp - the addresses of a loaded model's weights.
#pragma once

#include "models/qwen4exp/next/data/spec.hpp"

#include <string>
#include <vector>

namespace basalt::qwen4exp {

/// A matrix [rows][cols] on the card: rows of the pack's quantized blocks, or 16-bit values.
struct Matrix {
    const void* w = nullptr;
    int type = 0;
    int64_t rows = 0, cols = 0;
    uint64_t bytes = 0;
    bool plain() const { return is_plain16(type); }
    const uint16_t* w16() const { return static_cast<const uint16_t*>(w); }
};
/// A hyper-connection matrix [rows][cols]: 8-bit codes, then a 16-bit scale for each 32 of them.
struct Mix {
    const int8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    uint64_t bytes = 0;
};
/// How a half of a layer reads the residual streams and writes back (inject null: the head's, which writes nothing).
struct Read {
    const float* norm = nullptr;
    Mix down, up, inject;
    Matrix inject_whole;             ///< [kStreams][hyper] as the pack stores it, for prompt chunks (the trunk's layers)
};
struct DeltaNetWeights {
    Matrix qkv, z, out, alpha, beta;
    const float *conv = nullptr, *norm = nullptr, *dt = nullptr, *a = nullptr;
};
struct AttentionWeights {
    Matrix q, k, v, out;                    ///< q: every head's query and gate
    Matrix idx_q, idx_k;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
};
struct FfnWeights {
    Matrix router, shared_gate, gate, up, down;   ///< shared_gate: one row; the last three the shared expert's
};
struct LayerWeights {
    Layer layer;
    bool steered = false;   ///< a control vector follows its update
    Read mixer_read, ffn_read;
    DeltaNetWeights delta;
    AttentionWeights attn;
    FfnWeights ffn;
};
struct NgramWeights {
    Matrix key, value;
    const float *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr;
    const void* conv = nullptr;             ///< [hyper][4]
    bool conv_f16 = false;                  ///< in 16 bits as the pack has it (else F32)
};
struct HeadWeights {
    Matrix m;
    const void* screen = nullptr;           ///< a 2-bit copy that bounds the rows (a Q6_K head)
    bool planes = false;                    ///< a Q8_0 head rewritten in bit planes
};
struct EmbeddingWeights {
    const void* rows = nullptr;             ///< [vocab] in page-locked RAM the card reads
    const void* first = nullptr;            ///< the first `n_first` of them on the card
    int type = 0;
    int64_t n_first = 0;
    uint64_t row_bytes = 0;
};
/// The drafter: a layer of its own over [embedding | streams of the row before].
struct DraftWeights {
    Matrix from_embedding, from_streams;
    const float *embedding_norm = nullptr, *streams_norm = nullptr;
    Read head_read;
    LayerWeights layer;
    const uint8_t* experts = nullptr;       ///< its experts' blobs, draft_blob apart
};
struct Weights {
    EmbeddingWeights embedding;
    std::vector<LayerWeights> layers;
    NgramWeights ngram;
    Read head_read;
    HeadWeights head;
    DraftWeights draft;
};

/// What a tensor's 16-bit values become on the way to the card.
enum class Widen : uint8_t { None, Same, OnePlus, NegExp };

/// A tensor the model needs and where it goes.
struct Placed {
    std::string name;
    uint64_t bytes = 0;           ///< there
    Widen widen = Widen::None;    ///< other than None: 16-bit values in the pack, F32 there
    uint8_t* to = nullptr;
    bool in_ram = false, mix = false;
};
struct WeightPlan {
    Weights at;
    std::vector<Placed> tensors;
    std::string error;            ///< a tensor is missing or of a form its reader does not take
};

}  // namespace basalt::qwen4exp
