// include/basalt/models/qwen4exp/prefill/read_ahead_train.hpp - --read-ahead-train: the read-ahead predictor's sums.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::prefill {

/// The ridge regression of the read-ahead predictor (core/read_ahead_predictor.hpp), summed on the device from every
/// prompt chunk the prompt path reads.  For each source layer s, with x_s a token's FFN input (the router's BF16
/// input) and z the router logits `lead` layers later: A_s += [x_s 1]^T [x_s 1] and C_s += [x_s 1]^T z_{s+lead}.
/// A source layer's rows wait in page-locked RAM for the router `lead` layers on: `lead` buffers of `rows` tokens,
/// buffer l % lead holding layer l's chunks by position.  A chunk read through every layer before the next keeps one
/// chunk there; a layer-major read keeps its group's chunks, and layer l + lead pairs each chunk and then writes its
/// own rows in that chunk's place.  The device takes the pairs in pieces of `piece` rows.
class ReadAheadTrainer {
public:
    ReadAheadTrainer() = default;
    ~ReadAheadTrainer();
    ReadAheadTrainer(const ReadAheadTrainer&) = delete;
    ReadAheadTrainer& operator=(const ReadAheadTrainer&) = delete;

    static constexpr int64_t kPiece = 4096;
    /// Device bytes `init` takes.
    static size_t device_bytes(int n_layers, int n_embd, int n_expert, int lead, int64_t piece = kPiece);
    /// Page-locked RAM `init` takes for `rows` tokens a buffer.
    static size_t host_bytes(int n_embd, int lead, int64_t rows) { return (size_t) lead * (size_t) rows * (size_t) n_embd * 2; }
    bool init(int n_layers, int n_embd, int n_expert, int lead, int64_t rows, int64_t piece, std::string& err);
    /// Layer l of the chunk at position p0: its router's input x [T][n_embd] (BF16) and logits [T][n_expert], on
    /// `stream` (the prompt path's, which orders every copy of the rows).  A chunk of more than `rows` tokens is left
    /// out.
    void add(int l, int64_t p0, int64_t T, const uint16_t* x, const float* logits, void* stream);
    /// Solves every layer's regression and writes the predictor to `path` (`k`: experts per token).
    bool save(const std::string& path, int k, uint64_t fingerprint, std::string& err);
    /// Prompt tokens in the first source layer's sums.
    uint64_t tokens() const { return n_.empty() ? 0 : n_[0]; }

    /// The trainer the prompt path feeds (null: none), made by `start` for the life of the process.
    static ReadAheadTrainer* active();
    static ReadAheadTrainer* start(int n_layers, int n_embd, int n_expert, int lead, int64_t rows, std::string& err,
                                   int64_t piece = kPiece);

private:
    int n_layers_ = 0, n_embd_ = 0, n_expert_ = 0, lead_ = 2;
    int64_t rows_ = 0, piece_ = kPiece;
    void* handle_ = nullptr;   ///< cuBLAS
    int device_ = -1;
    float *A_ = nullptr, *ax_ = nullptr, *C_ = nullptr, *cz_ = nullptr;   ///< per source layer
    uint16_t *xd_ = nullptr, *zb_ = nullptr, *ones_ = nullptr;           ///< a piece's rows, logits and ones
    uint16_t* ring_ = nullptr;                                            ///< page-locked: lead buffers of rows_ tokens
    std::vector<uint64_t> n_;   ///< tokens per source layer
    struct Entry { int layer; int64_t p0, T, off; };
    std::vector<std::vector<Entry>> entries_;   ///< what each buffer holds
    bool too_long_ = false;
};

}  // namespace basalt::prefill
