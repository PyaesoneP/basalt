// include/basalt/models/qwen4exp/prefill/read_ahead_train.hpp - --read-ahead-train: the read-ahead predictor's sums.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::prefill {

/// The ridge regression of the read-ahead predictor (core/read_ahead_predictor.hpp), summed on the device from every
/// prompt chunk the prompt path reads.  For each source layer s, with x_s a token's FFN input (the router's BF16
/// input) and z the router logits `lead` layers later: A_s += [x_s 1]^T [x_s 1] and C_s += [x_s 1]^T z_{s+lead}.  A
/// source layer's rows wait in a ring of `lead` slots for the router `lead` layers on, so a chunk's layers must come in
/// order on one card (no layer-major read); a pair whose chunk does not match is left out.
class ReadAheadTrainer {
public:
    ReadAheadTrainer() = default;
    ~ReadAheadTrainer();
    ReadAheadTrainer(const ReadAheadTrainer&) = delete;
    ReadAheadTrainer& operator=(const ReadAheadTrainer&) = delete;

    /// Device bytes `init` takes for chunks of up to `rows` tokens.
    static size_t device_bytes(int n_layers, int n_embd, int n_expert, int lead, int64_t rows);
    bool init(int n_layers, int n_embd, int n_expert, int lead, int64_t rows, std::string& err);
    /// Layer l of the chunk at position p0: its router's input x [T][n_embd] (BF16) and logits [T][n_expert], on
    /// `stream` (the prompt path's).  A chunk of more than `rows` tokens is left out.
    void add(int l, int64_t p0, int64_t T, const uint16_t* x, const float* logits, void* stream);
    /// Solves every layer's regression and writes the predictor to `path` (`k`: experts per token).
    bool save(const std::string& path, int k, uint64_t fingerprint, std::string& err);
    /// Prompt tokens in the first source layer's sums.
    uint64_t tokens() const { return n_.empty() ? 0 : n_[0]; }

    /// The trainer the prompt path feeds (null: none), made by `start` for the life of the process.
    static ReadAheadTrainer* active();
    static ReadAheadTrainer* start(int n_layers, int n_embd, int n_expert, int lead, int64_t rows, std::string& err);

private:
    int n_layers_ = 0, n_embd_ = 0, n_expert_ = 0, lead_ = 2;
    int64_t rows_ = 0;
    void* handle_ = nullptr;   ///< cuBLAS
    int device_ = -1;
    float *A_ = nullptr, *ax_ = nullptr, *C_ = nullptr, *cz_ = nullptr;   ///< per source layer
    uint16_t *ring_ = nullptr, *zb_ = nullptr, *ones_ = nullptr;
    std::vector<uint64_t> n_;   ///< tokens per source layer
    struct Tag { int layer = -1; int64_t p0 = -1, T = -1; };
    std::vector<Tag> tags_;     ///< what each ring slot holds
    bool too_long_ = false;
};

}  // namespace basalt::prefill
