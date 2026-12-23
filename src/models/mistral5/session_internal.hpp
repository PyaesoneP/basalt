// src/models/mistral5/session_internal.hpp - one conversation of Mistral 5: its caches (each sparse attention layer's rows
// by position, the MTP block's), the DeltaProduct layers' states, and the forward of a decode window replayed from a CUDA
// graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per column, the
// experts compute per (row, slot) entry, the recurrence runs the rows in order with the arithmetic of one row at a time,
// the attention splits a row's keys by its own key count and the glue runs a block per row. A window does not write the
// DeltaProduct states: it reads the kept state and leaves its own after its last row beside it, with its rows' inputs;
// the next call, whose position says how many rows were kept, moves the kept state on by those rows (settle).
//
// Precision, as the reference runs it: the qscale products (attention, indexer queries, shared experts, dense MLPs, the
// MTP input) are MXFP8 weights against MXFP8 activations of the rows (block 32, the reference's scale rule); the routed
// experts MXFP4 against MXFP8; the DeltaProduct projections, the head, the router, the latent projections and the decay
// inputs BF16 against BF16-rounded rows.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/kv_arena.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

/// The forward's scratch for `R` rows (a decode window's).
struct Work {
    int R = 0;
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *conv = nullptr, *ab = nullptr;                       // a chunk's DeltaProduct convolution and decay rows
    float *proj = nullptr;                                      // [R][max(gdp_in, attn_qkv) rows]
    float *go = nullptr, *gn = nullptr;                         // [R][gdp out]
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *att = nullptr, *ffh = nullptr;
    float *xb = nullptr;                                        // [R][max K of a BF16 product]: its rows rounded to BF16
    void* xq = nullptr;                                         // MXFP8 planes of the widest product input
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    // the experts on the card: the pairs masked to them, sorted by expert, their latent and hidden planes
    int32_t *ex_ids = nullptr, *ex_bounds = nullptr, *ex_tok = nullptr, *ex_dst = nullptr, *ex_exp = nullptr, *ex_blk = nullptr;
    void* ex_sort = nullptr;
    void *ex_xq = nullptr, *ex_hq = nullptr;
    float* ex_h = nullptr;                                      // [R k][n_ff_exp]
    float* scores = nullptr;                                    // score_cap floats: a pass's rows of scores
    int64_t score_cap = 0;
    int pass = 0;                                               // rows an attention pass takes at most
    int32_t* sel = nullptr;                                     // [pass][top_k]
    void* attn_scr = nullptr;
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
};

/// The MTP block's chain: its scratch (one row), its inputs and its graphs by step. The steps run one at a time: each
/// next one only while the window policy can still verify the draft before it.
struct Drafts {
    Work w;
    float* hin = nullptr;       // [E] the hidden state the first step reads
    float* cat = nullptr;       // [2E]
    float* x = nullptr;         // [E] the block's input after the projection
    float* res = nullptr;       // [E]
    float* logits = nullptr;    // [V]
    float *lp = nullptr, *lp_scr = nullptr;
    int32_t* io = nullptr;      // [0] the first step's position, [1] its token, [2..] each draft
    int32_t* io_h = nullptr;    // pinned
    float* lp_h = nullptr;      // pinned
    std::map<int, core::CapturedGraph> graphs;   // by step and off_card (step | off_card << 8)
    std::set<int> direct;                         // steps run once outside a graph
    int pending = 0;   // the drafts asked for
    int done = 0;      // the steps launched
    long long steps = 0, skipped = 0;   // steps run and steps the policy made needless, over the session
};

/// The scratch of a prompt chunk of `R` rows (the attention's scores in passes of a bounded size; the routed experts'
/// of a chunk of kRows rows or fewer, which runs them as a window does, the prompt path batching the others').
void lay_chunk_work(Work& w, const Geometry& g, int R, int64_t context, const std::function<void*(size_t)>& a);

class PromptPath;

class Session final : public model::ModelSession {
public:
    explicit Session(Mistral5Model& m);
    ~Session() override;
    bool init(std::string& err);

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    int max_window() const override { return m_.drafts() > 0 ? m_.drafts() + 1 : 1; }
    /// The request's logit bias (n_vocab floats; null: none) for the draws that follow.
    model::Result set_logit_bias(const float* bias);

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;

    // session.cpp: the running state (what a position cannot be rewound to without it): the DeltaProduct layers' states
    // and convolution histories, and the MTP block's last final state. The caches are by position and stay valid below.
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    /// After the running state of `pos` was copied back in (running_state with save false): the session stands at `pos`.
    model::Result running_restored(int64_t pos);
    /// A request's picture rows by position (null: the token's embedding), read by the prompt's reads until set again;
    /// null for none. The vector and the rows it points at outlive the reads.
    void set_pictures(const std::vector<const float*>* rows) { pictures_ = rows; }
    /// The drafter's steps run and the steps its early stop left out, over the session.
    long long draft_steps() const { return ds_.steps; }
    /// Whether a read of `n` rows goes layer by layer (the prompt path, kLayersFrom rows or more).
    bool layer_read(int64_t n) const;
    /// The next read's stops: positions inside it whose running state a checkpoint takes after the read. A layer-major
    /// read cuts its chunks there and copies each layer's state out as it passes; running_state(pos, true) then hands
    /// out that copy. Used up by the next prefill_chunk.
    void set_read_stops(std::vector<int64_t> stops) { stops_ = std::move(stops); }
    long long draft_steps_skipped() const { return ds_.skipped; }
    /// Bytes of the running state.
    size_t running_bytes() const;
    bool fit(int64_t pos, bool shrink, std::string& err);
    int window_room(int64_t pos) const;
    /// The session's stream (the serving loop's checkpoint copies order on it).
    cudaStream_t stream() const { return stream_; }

    Mistral5Model& model() const { return m_; }

private:
    static model::Result stale() {
        return {model::Status::Error, "mistral5: a failed read left the conversation's state unknown: start it over"};
    }
    // session.cpp
    void* alloc(size_t bytes, bool& ok);
    bool work_init(Work& w, int R, std::string& err);
    bool head_back(std::string& err);
    bool settle(int64_t pos, std::string& err);
    int64_t keys_of(int64_t last) const;
    int64_t cells_for(int64_t pos) const;
    // session_forward.cpp
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    bool check(std::string& err);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 block-scaled tensor cores, the rows rounded to MXFP8.
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y);
    /// y [rows][ld_y] = bf16(x) [rows][K] . w^T, w BF16 [n_out][K].
    void bf16(Work& w, const uint16_t* wt, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y);
    void body(Work& w, int rows, int head, int64_t keys, bool window);
    /// A block's routed experts computed before its pass: the rows' pairs [rows * k][n_latent] and weights [rows][k].
    struct Routed {
        const float* pairs;
        const float* rw;
    };
    void block(Work& w, const BlockWeights& b, int rows, int64_t keys, bool window, const Routed* routed = nullptr);
    bool has_picture(int64_t pos0, int rows) const;
    void overlay_pictures(Work& w, int64_t pos0, int rows);
    void gdp(Work& w, const BlockWeights& b, int rows, bool window);
    // session_prompt.cpp: a read of `n` rows at pos0 layer by layer, in groups (prompt.hpp)
    bool read_layers(const int32_t* tokens, int n, int64_t pos0, const model::PrefillRequest& r, std::string& err);
    void kv_copy(const SdsaCache& c, uint8_t* stage, int64_t from, int64_t to, bool in);
    bool read_lent(const int32_t* tokens, int n, int64_t pos0, const model::PrefillRequest& r, std::string& err);
    friend class PromptPath;
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
              float* out);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   bool keys_only);
    void moe(Work& w, const MoeWeights& mw, const float* x, int rows, float* out);
    void moe_start(Work& w, const MoeWeights& mw, const float* x, int rows);
    /// A prompt chunk's routed experts' inputs from its streams: choices and weights into ids/rw [rows][k], the latent
    /// rows into rows row0.. of `latq` (MXFP8 planes of latq_rows rows).
    void moe_inputs(Work& w, const MoeWeights& mw, int rows, int32_t* ids, float* rw, void* latq, int64_t latq_rows,
                    int64_t row0);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, float* out);
    void card_experts(Work& w, const MoeWeights& mw, int rows);
    void staged_experts(Work& w, const MoeWeights& mw, int rows);
    void grouped_experts(Work& w, int rows, const unsigned long long* blobs);   // ex_ids masked already
    void dense_ffn(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* out);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err);
    // session_mtp.cpp
    bool mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err);
    bool draft_step(int j, std::string& err);

    Mistral5Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    Work w_;                                  // a window's
    std::vector<SdsaCache> caches_;           // [sparse attention layer]
    SdsaCache mtp_cache_;
    core::KvArena host_kv_;                   // with --kv-resident: each cache's rows past it, in RAM (the MTP's last)
    core::KvArena idx_;                       // each cache's indexer keys, on the card (the MTP's last)
    int64_t cells_ = 0;                       // the positions the caches are backed for (fit)
    uint64_t tier_room_ = 0, tier_idx_ = 0;   // the VRAM tier's room as it opened, and the indexer's bytes then
    // the DeltaProduct states: kept ([layer][heads][V][K]), a window's after its last row, its convolution histories
    // ([layer][conv - 1][conv_cols]); a window's rows' inputs, convolutions and decays ([layer][kRows][...])
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0;
    // a dense MXFP8 product's row bounds {0, r} and 128-row block bounds {0, ceil(r / 128)}, by rows r (0..kRows)
    int32_t *dense_bounds_ = nullptr, *dense_blk_ = nullptr;
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: off_card, keys' bound, head rows, rows
    std::set<uint64_t> direct_;
    float* logits_ = nullptr;                // [kRows][V]
    float* lp_ = nullptr;
    float* tap_ = nullptr;                   // [kRows][E] the last window's rows' final normed states
    float* h_last_ = nullptr;                // [E] the state of the row before mtp_next_
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    std::vector<int32_t> win_tok_;           // its tokens
    int64_t mtp_next_ = 0;                   // the MTP's caches hold the positions before it; h_last_ is the row before it
    Drafts ds_;
    int log_at_ = 0;                         // the row a window's choices take in its layers' logs (a draft step's: j)
    int drafted_ = 0;                        // draft steps logged since the last window
    std::unique_ptr<PromptPath> prompt_;     // null: prompts read in windows
    const std::vector<const float*>* pictures_ = nullptr;
    // the read's stops and their running states (pinned, laid out as running_state's regions); `at` -1: none held
    struct Snap {
        int64_t at = -1;
        float* host = nullptr;
    };
    std::vector<int64_t> stops_;
    std::vector<Snap> snaps_;
    bool snap_prepare(int64_t pos0, int64_t n, std::vector<int64_t>& inside, std::string& err);
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    bool stale_ = false;
    float* d_bias_ = nullptr;                // the request's logit bias
    float* d_redraw_bias_ = nullptr;         // one redraw's
    bool bias_on_ = false;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
};

}  // namespace basalt::models::mistral5
