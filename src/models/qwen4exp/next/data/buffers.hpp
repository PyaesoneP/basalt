// src/models/qwen4exp/next/data/buffers.hpp - the card's working memory: every buffer's address, by who uses it.
#pragma once

#include "basalt/kernels/blas.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "models/qwen4exp/next/data/settings.hpp"

#include <vector>

namespace basalt::qwen4exp {

constexpr int kNgramPast = 9;   ///< inputs of its convolution a stream column keeps

/// The scratch of a window of up to `rows` rows; every buffer is [rows][...].
struct Scratch {
    int rows = 0;
    // the inputs, copied from the exchange
    int32_t *tokens = nullptr, *step = nullptr;                    ///< step: bk::kStepCount words a row
    int32_t *pos = nullptr, *pos_k = nullptr, *pos_i = nullptr;    ///< a rotary position for each head: queries, keys, indexer queries
    float *embedded = nullptr, *streams = nullptr;                 ///< [width], [hyper]
    // a half's read, and what it writes back: the update, by the inject weights of its read
    float *mixed = nullptr, *update = nullptr;                     ///< [width]
    float *mixer_inject = nullptr, *ffn_inject = nullptr;          ///< [kStreams]
    float *low = nullptr, *rms = nullptr, *normed = nullptr;       ///< [rank], [kStreams], [hyper]
    void* blocks = nullptr;                                        ///< a product's input rows in 8-bit blocks
    float *z = nullptr, *value = nullptr;                          ///< [value_cols] a DeltaNet's gate, its output
    // an attention's
    float *q_gate = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;   ///< q_gate: each head's query, then its gate
    float *idx_q = nullptr, *scores = nullptr;                     ///< [kIdxHeads][kIdxDim], [idx_blocks]
    int64_t idx_blocks = 0, chosen_cells = 0;
    int32_t* chosen = nullptr;                                     ///< [chosen_cells]
    float *attn_work = nullptr, *attended = nullptr, *gated = nullptr;   ///< the last two [q_cols]
    // the experts'
    float *route = nullptr, *share = nullptr;                      ///< [experts], [used]
    int32_t* ids = nullptr;                                        ///< [used]
    void* expert_blocks = nullptr;                                 ///< the routed experts' input rows
    float *expert_work = nullptr, *pairs = nullptr;                ///< pairs: [used][width]
    void* shared_blocks = nullptr;
    float *shared_hidden = nullptr, *shared_up = nullptr, *shared_gate = nullptr, *shared = nullptr;   ///< [ff] twice, [1], [width]
    // the n-gram rows'
    float *ngram = nullptr, *ngram_key = nullptr, *ngram_value = nullptr;   ///< [width], [hyper], [width]
    float* ngram_work = nullptr;                                   ///< 2 [hyper]
    void* ngram_blocks = nullptr;                                  ///< the rows in 8-bit blocks
    // the head's
    float *final = nullptr, *logits = nullptr;                     ///< [width], [vocab]
};

/// The drafter's: the window's scratch, free once the window is through, but for the streams and the logits it left.
struct DraftScratch {
    Scratch s;
    // the inputs, one block: a row for each of the last window's rows, then one for each step
    int32_t* io = nullptr;
    int32_t *tokens = nullptr, *row = nullptr, *step = nullptr, *pos = nullptr;   ///< row: the draft's among the window's rows, and 0
    float *from_embedding = nullptr, *from_streams = nullptr;      ///< [width], [hyper] its input's two sides
    float* streams_normed = nullptr;                               ///< [hyper]
    void *side_blocks = nullptr, *row_blocks = nullptr;            ///< a product's input rows beside s.blocks
    int32_t* cells = nullptr;                                      ///< [s.chosen_cells] the positions a step attends to
    unsigned long long* group = nullptr;                           ///< [used] a step's experts, by address
    int32_t *group_start = nullptr, *group_counts = nullptr, *group_dst = nullptr, *group_row = nullptr;
    float* act_scales = nullptr;                                   ///< [width / 32] of the experts' input blocks
    int32_t* picked = nullptr;
    float* chance = nullptr;
};

/// A cache's keys, or its values: [page][head][position in the page].
struct KvRows {
    RowFmt fmt = RowFmt::Fp16;
    uint8_t* at = nullptr;
    uint16_t* scales = nullptr;   ///< of the 8-bit codes
};

/// The scratch of a prompt's chunk of up to `rows` rows; a buffer is [rows][...] unless it says otherwise. Those from
/// `normed` on lie in one region that the steps of a layer have in turn, so none outlives its step.
struct ReadBuffers {
    int rows = 0;
    int32_t *tokens = nullptr, *step = nullptr;                    ///< [group + 1], [group][bk::kStepCount]: a whole group's
    float* streams[2] = {};                                        ///< [hyper]; the second for groups of several chunks
    float* rms = nullptr;                                          ///< [kStreams]
    uint16_t *mixed = nullptr, *mixed_bf16 = nullptr;              ///< [width] a half's input, F16, and BF16 where a matrix takes that
    float *update = nullptr, *inject = nullptr;                    ///< [width], [kStreams]
    uint16_t* wide = nullptr;                                      ///< [wide_values] rows of a matrix as F16
    int64_t wide_values = 0;
    bk::RowBlas blas;
    KvRows whole_k, whole_v;                                       ///< [context] an attention layer's rows, where RAM holds some of them
    uint8_t* region = nullptr;
    uint64_t region_bytes = 0;
    // the streams' read
    uint16_t* normed = nullptr;                                    ///< [hyper]
    float* low = nullptr;                                          ///< [rank]
    uint16_t* low16 = nullptr;                                     ///< [rank]
    float* gates = nullptr;                                        ///< [hyper]
    // a DeltaNet's
    float *qkv = nullptr, *z = nullptr, *alpha_beta = nullptr;     ///< [conv_cols], [value_cols], [2 delta_heads]
    float *gate = nullptr, *beta = nullptr;                        ///< [delta_heads]
    float *conv = nullptr, *value = nullptr;                       ///< [conv_cols], [value_cols]
    uint16_t* value16 = nullptr;                                   ///< [value_cols]
    // an attention's
    float *q_gate = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;   ///< as in Scratch
    float *idx_k = nullptr, *idx_q = nullptr;                      ///< [kIdxDim], [kIdxHeads][kIdxDim]
    float* scores = nullptr;                                       ///< [kSelectRows][idx_blocks]
    int64_t idx_blocks = 0, chosen_cells = 0;
    int32_t* chosen = nullptr;                                     ///< [chosen_cells]
    float* attended = nullptr;                                     ///< [q_cols], and before it is written the selection's scratch
    uint64_t attended_bytes = 0;
    uint16_t* gated = nullptr;                                     ///< [q_cols]
    // the experts'
    float *route = nullptr, *share = nullptr;                      ///< [experts], [used]
    int32_t *ids = nullptr, *pair_at = nullptr, *row_of = nullptr; ///< [used]: the pair's place in the experts' order; a place's row
    float *shared_gate = nullptr, *shared_up = nullptr;            ///< [ff]
    uint16_t* shared_hidden = nullptr;                             ///< [ff]
    float *shared = nullptr, *shared_weight = nullptr;             ///< [width], [1]
    float* pairs = nullptr;                                        ///< [used][width]
    int batch_pairs = 0;                                           ///< pairs whose rows a batch's buffers hold
    uint16_t* hidden = nullptr;                                    ///< [batch_pairs][ff]
    // experts widened to 16 bits
    uint16_t* inputs = nullptr;                                    ///< [batch_pairs][width]
    float* ups = nullptr;                                          ///< [batch_pairs][2 ff] gate and up in turn
    uint16_t *expert_up = nullptr, *expert_down = nullptr;         ///< an expert's [2 ff][width] and [width][ff]
    // experts on the FP4 tensor cores (moe_fp4.hpp), their inputs as two FP4 terms with a scale
    int32_t* first_pair = nullptr;                                 ///< [experts + 1] of the layer's list
    unsigned long long* blob_at = nullptr;                         ///< [experts] the same experts' addresses
    void* input_codes = nullptr;                                   ///< [2 width]
    float* input_scales = nullptr;                                 ///< [1]
    int32_t *batch_pair = nullptr, *batch_tile = nullptr, *batch_block = nullptr;   ///< [kExpertsTogether + 1] where a batch's experts start
    void* hidden_codes = nullptr;                                  ///< of a batch's hidden values, and their scales
    float* hidden_scales = nullptr;
};
/// What a chunk's programs and the host hand each other, in mapped RAM: [rows][used] each, then as in ReadBuffers.
struct ReadExchange {
    int32_t *ids = nullptr, *pair_at = nullptr, *row_of = nullptr;
    int32_t* first_pair = nullptr;
    unsigned long long* blob_at = nullptr;
};

/// An attention layer's cache. Positions lie in pages of bk::QsaShapes::page_size.
struct KvCache {
    KvRows k, v;
    /// the indexer's: a key for each whole block of positions, the last block's keys so far, and what stands for a missing one
    float *pooled = nullptr, *tail = nullptr, *dead = nullptr;
    int32_t* block_pos = nullptr;
};

/// What a conversation has on the card.
struct State {
    std::vector<KvCache> kv;          ///< per attention layer
    KvCache draft_kv;                 ///< the drafter's (its layer has no indexer)
    const int32_t* pages = nullptr;   ///< [page] where it is: all are in their place
    int64_t cells = 0;                ///< positions the caches have addresses for
    int32_t* places = nullptr;        ///< [cells][3] a position's place in time, height and width (null: itself in each)
    float* delta = nullptr;           ///< [delta layer][delta_floats]
    float* ngram = nullptr;           ///< [hyper][kNgramPast]
    float *cos = nullptr, *sin = nullptr;   ///< [cells][rotated / 2] the rotary table
};

/// The last window's rows, until the commit says how many of them are kept.
struct Records {
    int rows = 0;                                                  ///< between two layers' rows
    float *conv_in = nullptr, *conv_out = nullptr;                 ///< [delta layer][rows][conv_cols]
    float *gates = nullptr, *betas = nullptr;                      ///< [delta layer][rows][delta_heads]
    float *idx_keys = nullptr, *idx_tails = nullptr;               ///< [attention layer][rows][kIdxDim], [attention layer][block - 1][kIdxDim]
    float* ngram = nullptr;                                        ///< [rows][hyper][kNgramPast] the history after each
    int32_t* commit = nullptr;                                     ///< [2 + rows] of commit_words
    bk::CommitCtl* claims = nullptr;                               ///< which layers' commits are done
};

/// Where the experts are, and the counters of a layer's hand-offs on the card.
struct ExpertTables {
    int32_t* slot = nullptr;                    ///< [layer][expert] its slot in VRAM, or -1
    unsigned long long* card = nullptr;         ///< [layer][expert] its address there, or 0
    unsigned long long* slot_at = nullptr;      ///< [slot] its offset from `slots`
    const uint8_t* slots = nullptr;
    bk::DmPlan* plan = nullptr;
    unsigned *arrivals = nullptr, *tail_sync = nullptr, *cpu_seen = nullptr;
    void* ring_blocks = nullptr;                ///< the ring's own copy of the experts' input blocks
    // the staged share (ram null: none)
    unsigned long long* ram = nullptr;          ///< [layer][expert] its address in RAM the card reads, or 0
    int32_t* share = nullptr;                   ///< [layer][bk::kDmCap + 1] the count staged for each number of misses
    uint8_t* staging = nullptr;
    int64_t stride = 0;
};

/// What the card and the CPU hand each other during a window, in mapped RAM.
struct Exchange {
    // to the card
    int32_t *tokens = nullptr, *step = nullptr, *pos = nullptr;    ///< as in Scratch
    int32_t* commit = nullptr;                  ///< [3 + rows] commit_words
    float* ngram = nullptr;                     ///< [rows][width]
    uint32_t* ngram_in = nullptr;               ///< 1 once `ngram` is written
    float* results = nullptr;                   ///< [rows * used][width] the pairs the CPU computed
    uint32_t* done = nullptr;                   ///< the layers whose results are written
    // from it
    uint32_t* begun = nullptr;                  ///< the last commit the card knows of
    uint32_t* rung = nullptr;                   ///< the layers whose ring is written
    bk::DmRing* rings = nullptr;                ///< [layer]
    float* inputs = nullptr;                    ///< [layer][rows][width]
    uint8_t* input_blocks = nullptr;            ///< [layer][rows] the same in 8-bit blocks
    int32_t* picks = nullptr;                   ///< [rows]
    float* chances = nullptr;                   ///< [rows] of the tokens after them
    int32_t* drafted = nullptr;                 ///< [drafts]
    float* draft_chances = nullptr;             ///< [drafts] the drafter's own
};

}  // namespace basalt::qwen4exp
