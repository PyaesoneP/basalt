// src/models/mistral5/next/calc/forward.hpp - the model's forward as programs for the card.
//
// A row's result does not depend on the other rows of its call. A window reads the kept DeltaProduct states and leaves its
// own after its last row beside them, with its rows' inputs; settle_program moves the kept states on by the rows that were
// kept.
#pragma once

#include "models/mistral5/next/data/buffers.hpp"
#include "models/mistral5/next/data/streams.hpp"
#include "models/mistral5/next/data/weights.hpp"
#include "next/calc/program.hpp"

namespace basalt::mistral5 {

/// Where the windows' experts are: some in VRAM, some not, some of those staged.
struct TierUse {
    bool on_card = false, off_card = true, staged = false;
};

/// The model and the conversation's buffers, by address.
struct Card {
    const Spec& spec;
    const Weights& w;
    const State& state;
    const ExpertTables& experts;
    TierUse use;
};

/// Rows [pos, pos + rows) of a prompt whose streams come from RAM in place of their tokens' embeddings (a picture's).
struct Overlay {
    int64_t pos = 0;
    int rows = 0;
    const float* from = nullptr;
};
/// The parts of `all` inside [pos, pos + rows).
std::vector<Overlay> overlays_in(const std::vector<Overlay>& all, int64_t pos, int rows, int width);

/// The forward under construction: each function appends one part of it to `p`, over the first `rows` rows of `s`.
struct Forward {
    const Card& c;
    const Scratch& s;
    next::Program& p;
    int rows;

    next::On main() const { return next::on(p, kMain); }
    /// The rows' embeddings into the streams, the rows of `pictures` (positions counted from the call's first) over them.
    void embed(const std::vector<Overlay>& pictures) const;
    /// y = x . m^T, the rows rounded to MXFP8.
    void mx8(const Mx8& m, const float* x, float* y) const;
    /// y = bf16(x) . m^T.
    void bf16(const Bf16& m, const float* x, float* y) const;
    /// The same for rows already in s.rounded.
    void bf16_rounded(const Bf16& m, float* y) const;
    void dense(const Mx8& up, const Mx8& down, const float* x, float* y) const;
    void delta_product(const BlockWeights& b, bool window) const;
    void attention_keys(const AttentionWeights& a, const SdsaCache& cache, const float* x, bool queries) const;
    void attention(const AttentionWeights& a, const SdsaCache& cache, const float* x, int64_t keys, float* y) const;
    /// The routed experts of the inputs s.moe_in, up to the CPU's start (`log_row`: the row their choices take in the log).
    void experts_begin(const ExpertWeights& m, int log_row) const;
    /// Their results joined and combined into s.routed.
    void experts_end(const ExpertWeights& m) const;
    /// The pairs' weighted sum (pairs [rows * used][latent], weights [rows][used]) into s.routed.
    void combine(const ExpertWeights& m, const float* pairs, const float* share) const;
    /// One block; `pairs` and `share`: its experts' results when they ran before (else null).
    void block(const BlockWeights& b, int64_t keys, bool window, const float* pairs = nullptr, const float* share = nullptr) const;
    void final_norm() const;

private:
    void product(const Bf16& m, const uint16_t* packed, float* y) const;
    void sorted_pairs(const unsigned long long* blobs) const;
};

/// A window of `rows` rows whose tokens and positions are in s.tokens and s.pos: every row's final state into
/// state.finals, the head over the last `heads` rows into state.logits. `keys`: keys_bound of its last row; `pictures`:
/// overlays_in of the window.
next::Program window_program(const Card& c, const Scratch& s, int rows, int heads, int64_t keys,
                             const std::vector<Overlay>& pictures = {});

/// Whatever a window's program is built from beside its inputs, as the key it is recorded under.
uint64_t window_key(int rows, int heads, int64_t keys, bool off_card);
/// The same for a step of the drafter's chain.
uint64_t draft_key(int step, bool off_card);

/// A call's inputs as Scratch has them, io_stride(room) of them into `io`.
void call_inputs(const int32_t* tokens, int rows, int64_t pos, int64_t room, int32_t* io);
/// The chain's after `anchor`, the token at `pos`: the steps' positions, then the anchor.
std::vector<int32_t> draft_inputs(int32_t anchor, int64_t pos);

/// Step `step` of the drafter's chain, its draft into d.tokens[step + 1] with its log probability.
next::Program draft_program(const Card& c, const DraftState& d, int step, int64_t context);

/// The drafter's cache rows of a call's kept rows: a position's row reads the token after it and its own final state, so
/// they are the row before the call (state.last, when there is one: `before`) and all kept rows but the last, whose state
/// becomes state.last. `call`: the call's scratch, its inputs still in it; `one`: a scratch of one row.
void draft_keys(const Card& c, const Scratch& call, const Scratch& one, const float* finals, int kept, bool before,
                next::Program& p);

/// The conversation back at position 0.
next::Program reset_program(const Card& c);

/// The conversation moved on by the first `kept` of the last window's `rows` rows (`before`: a row came before them).
next::Program settle_program(const Card& c, const Scratch& window, const Scratch& draft, int rows, int kept, bool before);

/// The running state (read.hpp's running_layout) between the card and `ram`.
next::Program state_program(const Card& c, uint8_t* ram, bool drafts, bool out);

/// The experts the last window's `rows` rows and the drafter's `drafts` steps chose, as layer * experts + expert, layer
/// after layer over the first `live` ones. `log`: the choices as their programs left them, [layer][kMoePairs].
std::vector<int32_t> routed_experts(const Spec& s, int live, const int32_t* log, int rows, int drafts);

/// A dense product's row bounds {0, r} and its bounds in 128-row blocks, for r = 0..rows.
void dense_bounds(int rows, std::vector<int32_t>& bounds, std::vector<int32_t>& blocks);

}  // namespace basalt::mistral5
