// src/models/qwen4exp/next/data/spec.hpp - what a pack of the Qwen4 family says about its model.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::qwen4exp {

namespace bk = basalt::kernels;
using models::qwen4exp::Shape;

// the widths every member of the family shares
constexpr int kStreams = 4;                 ///< hyper-connection streams
constexpr int kHeadDim = 256, kKvHeads = 2; ///< the attention's
constexpr int kIdxHeads = 4, kIdxDim = 128; ///< its indexer's
constexpr int kDeltaKeys = 16, kDeltaDim = 128, kDeltaConv = 4;   ///< a DeltaNet's key heads, head width, convolution
constexpr int kNgramHeads = 16;             ///< n-gram table rows a token reads
constexpr float kEps = 1e-6f;

constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeBf16 = 30;   ///< the pack's ids of the plain formats
constexpr bool is_plain16(int type) { return type == kTypeF16 || type == kTypeBf16; }

enum class Mixer : uint8_t { DeltaNet, Attention };

struct Layer {
    Mixer mixer = Mixer::DeltaNet;
    int state = 0;       ///< its index among the layers of its kind
    bool ngram = false;  ///< the n-gram embedding joins the streams before it
};

struct Spec {
    std::string arch;                    ///< the metadata's keys start with it
    int shape = 0;                       ///< the kernels' shape: models::qwen4exp::kShapes[shape]
    int width = 0, heads = 0, delta_heads = 0, ff = 0, rank = 0, used = 0, experts = 0, vocab = 0;
    int64_t context = 0;                 ///< the positions the model was trained for
    double rope_base = 0;                ///< the rotary embedding's lowest frequency is 1 / rope_base
    std::string rope_scaling;            ///< how the pack extends its positions past the trained ones, "" where it does not say
    double rope_factor = 0, rope_trained = 0;   ///< by how much, and from how many (0: it does not say)
    std::vector<Layer> layers;
    int delta_layers = 0, attn_layers = 0;
    std::vector<bk::cpu::NativeFmt> expert_fmt;   ///< per layer
    uint64_t max_blob = 0;
    int plain = kTypeF16;                ///< the format of its matrices of 16-bit values
    int draft_experts = 0, draft_expert_type = 0;   ///< the drafter's (0 experts: the pack has none)
    uint64_t draft_blob = 0;

    int64_t hyper() const { return (int64_t) kStreams * width; }
    int64_t q_cols() const { return (int64_t) heads * kHeadDim; }
    int64_t kv_cols() const { return (int64_t) kKvHeads * kHeadDim; }
    int64_t value_cols() const { return (int64_t) delta_heads * kDeltaDim; }                    ///< a DeltaNet's output
    int64_t conv_cols() const { return 2ll * kDeltaKeys * kDeltaDim + value_cols(); }           ///< its q | k | v
    int64_t delta_state() const { return (int64_t) kDeltaDim * delta_heads * kDeltaDim; }        ///< floats of its matrices
    int64_t delta_floats() const { return delta_state() + conv_cols() * (kDeltaConv - 1); }      ///< and its convolution's tail
    uint64_t blob_bytes(int layer) const { return expert_fmt[(size_t) layer].bytes; }
};

/// A range of the file and where it lies in the tensor on the card.
struct Piece {
    uint64_t offset = 0, bytes = 0, to = 0;
};
struct Tensor {
    int type = 0;
    int64_t rows = 0, cols = 0;         ///< a vector has one row
    std::vector<Piece> pieces;
};

/// An 8-bit copy of a hyper-connection matrix in the file: rows x cols codes, then the rows' scales.
struct MixEntry {
    int rows = 0, cols = 0;
    uint64_t offset = 0, bytes = 0;
};

/// `error` says why the file is not a pack this engine runs; the rest then means nothing.
struct Pack {
    Spec spec;
    std::map<std::string, Tensor> tensors;         ///< the drafter's are under "mtp."
    std::map<std::string, MixEntry> mixes;
    uint64_t draft_experts_at = 0;                 ///< the drafter's experts in the file, one after another
    std::string error;
};

}  // namespace basalt::qwen4exp
