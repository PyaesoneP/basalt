// src/models/mistral5/next/data/buffers.hpp - the card's working memory: every buffer's address, by who uses it.
#pragma once

#include "models/mistral5/next/data/spec.hpp"

#include <vector>

namespace basalt::mistral5 {

constexpr int kMaxDrafts = 3;        ///< tokens the drafter writes after an anchor at most
constexpr int kSharedTokens = 64;    ///< room for a window's picks and the ones drawn again

/// A call's inputs for `rows` rows: the tokens, the position before the first, the positions.
constexpr int64_t io_stride(int64_t rows) { return 2 * rows + 1; }

/// The scratch of a forward over up to `rows` rows.
struct Scratch {
    int rows = 0;
    int32_t *tokens = nullptr, *pos = nullptr;                    ///< [rows] each: a call's inputs; pos[-1] the position before them
    float* streams = nullptr;                                     ///< [rows][kStreams][width]
    float *mix_in = nullptr, *moe_in = nullptr, *ff_in = nullptr; ///< the sublayers' normed inputs [rows][width]
    float *update = nullptr, *routed = nullptr, *final = nullptr; ///< [rows][width]
    float *rounded = nullptr;                                     ///< [rows][width] a BF16 product's rows
    float *proj = nullptr;                                        ///< the mixer's first product
    float *conv = nullptr, *betas = nullptr, *gdp_out = nullptr, *gdp_norm = nullptr;
    float *idx_in = nullptr, *idx_q = nullptr, *idx_kw = nullptr, *idx_qf = nullptr, *idx_qw = nullptr, *attended = nullptr;
    float *hidden = nullptr;                                      ///< a dense MLP's rows
    void* planes = nullptr;                                       ///< the widest MXFP8 product's rows
    int64_t score_cap = 0;                                        ///< floats in `scores`: the attention goes in passes
    float* scores = nullptr;
    int32_t* chosen = nullptr;                                    ///< [rows][top_k]
    void* attn = nullptr;
    // the routed experts
    int32_t* ids = nullptr;                                       ///< [rows][used]
    float *route = nullptr, *share = nullptr, *latent = nullptr, *latent_sum = nullptr;
    float* pairs = nullptr;                                       ///< [rows * used][latent]
    struct Sorted {
        int32_t *mine = nullptr, *bounds = nullptr, *row = nullptr, *to = nullptr, *expert = nullptr, *blocks = nullptr;
        void* scratch = nullptr;
        void *in = nullptr, *mid = nullptr;                       ///< MXFP8 rows before and after the up product
        float* hidden = nullptr;                                  ///< [pairs][expert_ff]
    } sorted;
    // a prompt chunk's BF16 products run on cuBLAS (blas null: a window)
    void* blas = nullptr;
    uint16_t* packed = nullptr;                                   ///< [rows][widest BF16 input]
};

/// What a conversation has on the card.
struct State {
    std::vector<SdsaCache> caches;   ///< per attention layer
    SdsaCache draft_cache;
    float *gdp = nullptr, *tail = nullptr;       ///< the DeltaProduct states [layer][gdp_state], their convolutions' last inputs
    float* last = nullptr;                       ///< [width] the final state of the row before the conversation's position
    // the last window's rows, until the next call says how many of them were kept
    float *gdp_after = nullptr;                  ///< the states after all of them
    float *rec_in = nullptr, *rec_conv = nullptr, *rec_betas = nullptr;   ///< [layer][kRows][...]
    float* finals = nullptr;                     ///< [kRows][width]
    float* logits = nullptr;                     ///< [kRows][vocab]
    int32_t *bounds = nullptr, *blocks = nullptr;   ///< [r][2]: a dense product's rows {0, r} and their 128-row blocks
    int32_t* picks = nullptr;                    ///< [kSharedTokens]
    float *logprobs = nullptr, *logprob_scratch = nullptr;
    float *bias = nullptr, *redraw_bias = nullptr;   ///< [vocab]
};

/// The drafter's chain, one row a step.
struct DraftState {
    Scratch s;
    float *state = nullptr, *joined = nullptr, *in = nullptr, *mixed = nullptr, *logits = nullptr;
    float *logprobs = nullptr, *logprob_scratch = nullptr;
    int32_t* pos = nullptr;       ///< [kMaxDrafts] the steps' positions
    int32_t* tokens = nullptr;    ///< [1 + kMaxDrafts] the anchor, then each draft
};

/// The routed experts' tables on the card and the hand-off to the CPU in mapped RAM.
struct ExpertTables {
    unsigned long long* card = nullptr;       ///< [layer][expert] its blob in VRAM, or 0
    int32_t* log = nullptr;                   ///< [layer][kMoePairs] the experts each window chose
    uint32_t* ticket = nullptr;
    MoeBell* bell = nullptr;                  ///< mapped, like the four below
    float* rows_out = nullptr;                ///< [kRows][latent] the CPU's inputs
    int32_t* ids_out = nullptr;               ///< [kMoePairs]
    float* pairs_in = nullptr;                ///< [kMoePairs][latent] the CPU's results
    // the staged share (staging null: none)
    unsigned long long *ram = nullptr, *live = nullptr;   ///< the blobs in RAM the card reads; `card` with this window's staged ones
    int32_t *share = nullptr, *no_share = nullptr;        ///< the count staged for each number of misses, and none for any
    int32_t* kind = nullptr;                              ///< [kMoePairs] each pair's tier
    uint8_t* staging = nullptr;
    int64_t stride = 0;
};

/// A prompt read's buffers: a group of chunks goes through the blocks one after another.
struct ReadBuffers {
    Scratch s;
    int rows = 0;                          ///< a chunk's at most
    int chunks = 0;                        ///< a group's at most
    int run_chunks = 0;                    ///< chunks whose routed experts run together
    float* streams[2] = {};                ///< chunk c's in [c & 1]
    int32_t* io = nullptr;                 ///< [chunk][io_stride(rows)]: a call's inputs as Scratch has them
    uint8_t* kv = nullptr;                 ///< one attention layer's rows, when some are kept in RAM
    unsigned long long* slots = nullptr;   ///< [expert] the pass's layer on the card
    struct Stash {                         ///< the next pass's routing, computed as a chunk leaves this one
        int32_t* ids = nullptr;            ///< [group rows][used]; -1: the row's experts run with its chunk
        float* share = nullptr;
        uint8_t* latent = nullptr;         ///< [run] MXFP8 planes, latent_stride apart
    } stash[2];
    int64_t latent_stride = 0;
    Scratch::Sorted run;                   ///< a run's pairs by expert; `hidden` and `mid` hold kPiece of them
    int32_t *piece_bounds = nullptr, *piece_blocks = nullptr;
    float* pairs = nullptr;                ///< [run rows * used][latent]
};

}  // namespace basalt::mistral5
