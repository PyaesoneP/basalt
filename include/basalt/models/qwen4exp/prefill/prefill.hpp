// include/basalt/models/qwen4exp/prefill/prefill.hpp - batched prompt processing.
//
// The prompt's positions [pos0, pos0 + n) are processed in chunks of `chunk` tokens through all 48 layers, leaving
// the session state (GDN recurrence and conv state, QSA KV pools and indexer, PLE history) where the token path
// would have left it; the decode loop then continues with the next token.  Per layer: the projections are
// tensor-core GEMMs (quantized weights dequantized to FP16 on the fly, BF16 weights as they are), the recurrences
// walk the chunk inside one kernel, and the routed experts are grouped by expert: resident ones are read from the
// VRAM tier, the others streamed from the host arena through a pinned ring on a copy stream.
//
// Requires the native weights: every quantized projection must carry its GGUF blocks.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/weights.hpp"

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace basalt::kernels::cpu { class ExpertPool; }

namespace basalt::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;     ///< host time staging non-resident experts
    int64_t experts_streamed = 0;   ///< expert blobs copied host -> device
    int64_t experts_dma = 0;        ///< ...of which straight from the pinned arena (no CPU copy)
    int64_t experts_resident = 0;   ///< expert-layer groups served from the VRAM tier
    int64_t experts_cpu = 0;        ///< experts computed on the CPU pool instead of streamed
    double cpu_share = 0;           ///< the share of the streamed experts the CPU took last
    double ms_ple = 0;
};

}  // namespace basalt::prefill
namespace basalt::core { class MtpDrafter; }
namespace basalt::prefill {

class Prefill {
public:
    /// The draft layer's K/V for prompt cells [cell0, cell0 + n) from their final residual rows `R_rows`
    /// (device) and `next_tokens` (host: the token at cell+1), in batches through this path's GEMMs and its idle
    /// scratch - call it from on_chunk.  false with `err` empty: not applicable here (a hybrid K/V, another
    /// device, too little scratch), the caller runs the drafter's own pass.  Not bit-identical to that pass: the
    /// drafts may differ, never the target's tokens' logits.
    bool draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                  std::string& err);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    /// Frees every buffer, stream and event `init` made (as the destructor does) and starts over empty, so `init` can
    /// run again - with a smaller chunk when the first one did not fit.  The callbacks stay.  The device `init` ran on must be current.
    void reset();

    /// `host_res`: the static residency table (n_layers x n_expert, slot or -1) or null; `cache` its slots.
    /// `borrow`/`borrow_bytes`: device memory to carve every buffer from (the top slots of the expert cache,
    /// lent for the prompt and refilled after it); null = allocate normally.
    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0);

    /// Copies the experts `experts[i]` (layer * n_expert + expert) into `cache`'s slots `slots[i]`: the ones held
    /// page-locked straight from RAM, the others through the stager (read side by side, from the model file where they
    /// live there).  Returns once every copy is done.  The stream must be idle (between prompts).
    bool fill_slots(const int32_t* experts, const int32_t* slots, size_t n, core::ExpertCache& cache, std::string& err);

    /// With borrowed buffers: lay them out again for chunks of `chunk` tokens (at most `init`'s) in `borrow` - a
    /// request lends only the slots its prompt needs.  The stream must be idle (between prompts).
    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err);
    int64_t chunk() const;
    /// The next runs read their first chunk with at most `tokens` tokens (0: every chunk is `chunk()` long), so the
    /// rows it waits for before layer 1 are few; the chunks after it are `chunk()` long.
    void set_head_chunk(int64_t tokens) { head_chunk_ = tokens; }
    /// Points the prompt path at another session's state (a view of `ss` with a batch slot's state fields) for the
    /// next runs; the buffers stay.
    void set_session(core::SessionState& ss);

    /// The share of the streamed experts' bytes DMA-able straight from pinned RAM (1 = all); sizes the prompt path's
    /// lend cap.
    static void set_pinned_share(double share);

    /// The chunk size from which every expert streams (below it only the routed experts are staged); before init, which sizes the buffers by it.
    static constexpr int64_t kStreamAllMinDefault = 6144;
    /// The stream-all chunk size under a layer-major read (set_layer_major): its passes stream each expert once a group.
    static constexpr int64_t kLayerMajorStreamMin = 2048;
    static void set_stream_all_min(int64_t tokens);

    /// Layer-major reads (0: off): a prompt of several chunks is read in groups of at most `tokens` tokens, each group
    /// layer by layer - every chunk of the group through layer l, then through layer l + 1 - with the rows waiting in
    /// pinned host memory between layers (the full residual width, 40 KiB a token), so each layer's experts stream
    /// once per group instead of once per chunk.  The same arithmetic as chunk by chunk.  `on_chunk` then runs once
    /// per group, at its end (where every layer stands at the same position), with the group's last chunk, and
    /// `should_stop` is asked between groups; a draft layer takes each chunk's rows through `on_chunk_rows`.  Before
    /// `init`: it sizes the streamed ring (one slot per expert of a layer).
    static void set_layer_major(int64_t tokens);
    static int64_t layer_major();
    /// A layer-major read's groups of a prompt of `n` tokens: whole chunks of the chunk-by-chunk cut (the first `head`
    /// tokens long when 0 < head < chunk and n > chunk, then `chunk` each), at most `group` tokens a group but at least
    /// one chunk.  Each is {first token, end, its last chunk's length}.
    struct Group { int64_t a, b, last; };
    static std::vector<Group> layer_major_groups(int64_t n, int64_t chunk, int64_t head, int64_t group);

    /// The streamed ring's depth for the layouts made from now on (`relayout`, `bytes_needed`, `ring_slots_for`); at
    /// most the one `init` laid out.  A shallower ring takes fewer of the lent cache slots.
    static void set_ring_depth(int slots);
    /// The ring depth of the current layout.
    int ring_depth() const;
    static double pinned_share();

    /// Device bytes `init` needs for a chunk of `chunk` tokens (what a borrowed region must hold).
    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk);

    /// Lays every buffer of a chunk of `chunk` tokens out over a region of exactly `bytes_needed` bytes without
    /// touching device memory (the pointers are never dereferenced) and reports the bytes the layout took; false when
    /// a buffer, or one of the sets that share the scratch region, does not fit.  `with_source`: the layout streams
    /// experts.  For tests of the sizing.
    static bool layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source,
                            uint64_t* used, uint64_t* capacity);

    /// The streamed ring's slot count for a chunk of `chunk` tokens.
    static int64_t ring_slots_for(int64_t chunk);

    /// Positions [pos0, pos0 + n) holding `tokens`; `ss.ple_prev` must be the two tokens before pos0 (oldest
    /// first, -1 for none) and is advanced to the last two of these.
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);

    /// For the next `run` (which must start at `run_pos0`): once its first chunk's n-gram rows have landed, the rows of
    /// `tokens[from, to)` (the prompt's later parts) are read into the row cache on a thread, so the runs that read
    /// them find the rows in memory.  Needs `from >= 2`; `to` is cut to what the cache holds.  Cleared by that run.
    void set_ple_warm(const int64_t* tokens, int64_t run_pos0, int64_t from, int64_t to);

    const PrefillStats& stats() const { return stats_; }

    /// Starts counting, per (layer, expert), the routed entries of the prompt rows read, from zero.  Call with the stream idle (between requests).
    void route_hist_reset();
    /// Adds the counts since `route_hist_reset` (n_layers x n_expert) into `out`
    /// and the prompt tokens they cover into `tokens`, and stops counting.  False when counting was not started.
    bool route_hist_take(std::vector<uint32_t>& out, int64_t& tokens);

    /// The CPU expert pool (idle while a prompt is read). A chunk below stream_all_min() tokens hands it the
    /// non-resident experts with a host copy that few of its tokens route to, instead of streaming them; their rows
    /// go to the tail of Dm unweighted, and the combine weights them. The share is set by
    /// set_cpu_share(). Only for a pool no other thread runs meanwhile. Null: every expert on the GPU.
    void set_cpu_pool(kernels::cpu::ExpertPool* pool);
    /// The share, 0 to 1 (default 0.6), of the streamed experts the CPU computes; 0 leaves them all to the GPU. Fixed
    /// for the run, so the output does not depend on timing.
    void set_cpu_share(double share);

    /// Called after every chunk with the chunk's final multi-stream residual rows (device,
    /// T x hc*n_embd, valid until the next chunk) and the chunk's first position; the MTP draft layer builds its
    /// K/V from them.  The prefill stream is synchronized before the call.
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;

    /// A layer-major read with a consumer of each chunk's final rows (the draft layer's K/V): `on_chunk_rows` gets every
    /// chunk's rows as its last layer ends, in order, and `on_chunk_report` replaces `on_chunk` at a group's end (where
    /// every layer stands at the same position), with the group's last chunk.  Unset: `on_chunk` runs at the group's
    /// end, so it must not need the other chunks' rows.  A chunk-by-chunk read calls only `on_chunk`.
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk_rows;
    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk_report;

    /// Called on the host before each layer of a chunk with the layers done so far, the layer count, the chunk's
    /// length and first position.  No device work is added; the MoE layers' routing readback keeps the host in step
    /// with the GPU.
    std::function<void(int64_t layers_done, int64_t n_layers, int64_t T, int64_t pos0)> on_layer;

    /// Checked before every chunk: true stops the prompt early (`run` returns false with err "cancelled").
    std::function<bool()> should_stop;
    /// The vision path: HOST rows (n_embd floats) indexed by absolute position, read in place of the token
    /// embedding where non-null (an image's <|image_pad|> cells).  Null (default): every position embeds its token.
    const float* const* embd_rows = nullptr;


private:
    struct Run;
    bool run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    bool layer_major_fits(int64_t n) const;
    bool run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    // a layer-major pass: the layers [pass_lb_, pass_le_) it runs (-1: to the last), the rows it reads (null: it embeds
    // the tokens) and where each chunk's rows go at its end (host, pinned)
    int64_t pass_lb_ = 0, pass_le_ = -1;
    const float* lm_in_ = nullptr;
    float* lm_out_ = nullptr;

    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;
    int64_t head_chunk_ = 0;

    bool carve(std::size_t T, void* alloc);   // the device buffers of a chunk (src/models/qwen4exp/prefill/layout.hpp's Alloc)
    void release();                          // the destructor's cleanup (also `reset`'s)
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

}  // namespace basalt::prefill
