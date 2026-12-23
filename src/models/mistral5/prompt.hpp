// src/models/mistral5/prompt.hpp - a Mistral 5 session's prompt path, layer-major as the fork reads long prompts
// (qwen4exp's Prefill::run_layer_major): a read runs in groups of up to --prefill-layer-major rows, and a group runs
// block by block, each pass one block over all of the group's chunks. The group's rows (the three residual streams) live
// in pinned RAM between the passes, each chunk's copied in and out on their own streams beside the work; a pass's
// layer of routed experts is copied into the card once and every chunk of the pass reads it there, while the stager's
// threads read the next MoE layer's blobs from the pack into pinned buffers. The DeltaProduct states and the caches of
// a layer advance chunk after chunk as in a chunk-by-chunk read; only the order of the layers and chunks changes.
//
// The routed experts run for runs of kRunRows rows, not chunk by chunk: a block's MoE reads its rows before its mixer,
// so the pass before computes its router and latent rows as each chunk leaves it (stashed for the group, two stashes
// for two passes), and the pass runs a run's experts before the run's first chunk - each expert's weights read once
// for some 80 rows of it, not once for 10.
//
// The products: the MXFP8 ones through the kernel the windows use (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS
// against the rows rounded to BF16, the routed experts' MXFP4 codes widened to E4M3 against MXFP8 rows (W4A8), sorted
// by expert, their hidden rows kPiece pairs at a time.
#pragma once

#include "basalt/core/kv_arena.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill {
struct Stager;
}

namespace basalt::models::mistral5 {

struct Work;

class PromptPath {
public:
    static constexpr int kGroup = 64;          ///< experts a copy event covers
    static constexpr int kRunRows = 4096;    ///< rows whose routed experts run together (whole chunks, one at least)
    static constexpr int kPiece = 4096;        ///< (row, slot) pairs whose hidden rows the card holds at once
    static constexpr int kStagerRing = 256;    ///< pinned blobs the stager reads ahead (half a layer)
    static constexpr int64_t kKeepRows = 4096; ///< a group's rows that stay backed between reads

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    /// The buffers for chunks of `rows` rows, groups of up to `group` rows, and the stager. The card's buffers are
    /// packed into `region` (region_bytes of them) when it is given: the head's memory, the head lent while a read or a
    /// checkpoint's copy uses them (hold).
    bool init(int rows, int64_t group, uint8_t* region, uint64_t region_bytes, std::string& err);
    /// Pinned RAM for the rows of a read of `n` rows whose chunks are cut at `stops` positions (its widest group's), before
    /// begin_read; end_read gives back what is past kKeepRows. On failure nothing has changed.
    bool back_rows(int64_t n, size_t stops, std::string& err);
    /// A read's layer of expert slots: the VRAM tier's loan (Experts::lend), returned by end_read.
    bool begin_read(cudaStream_t st, std::string& err);
    bool end_read(cudaStream_t st, std::string& err);
    /// The card's buffers are the path's from here: in the head's memory, the head is lent (the model's head_ready
    /// reads it back before a window's logits).
    void hold() {
        if (in_head_) m_.lend_head();
    }
    /// The card's buffers init takes for chunks of `rows` rows in groups of up to `group` rows (the experts' slots are
    /// the tier's): `own` through cudaMalloc, `packed` into a region.
    struct Bytes {
        uint64_t own = 0, packed = 0;
    };
    static Bytes card_bytes(const Mistral5Model& m, int rows, int64_t group);
    static constexpr uint64_t kSpare = 256ull << 20;   ///< free beside the path's own buffers (cuBLAS)
    int rows() const { return rows_; }
    int64_t group() const { return group_; }
    Work& work() { return *w_; }
    /// With --kv-resident: the card's room for one attention layer's rows, every position's, through its pass (null
    /// without it).
    uint8_t* kv_stage() const { return kv_stage_; }

    // ---- a group
    /// The group's tokens and positions to the card ([chunk][tokens R | positions R]): chunk c holds lens[c] rows (at
    /// most rows(), at most group() / rows() chunks), one after another from pos0.
    void group_begin(const int32_t* tokens, const std::vector<int>& lens, int64_t pos0, cudaStream_t st);
    /// Chunk c of the group: the work's io at its tokens and positions, its streams buffer, the dense products' bounds.
    void chunk_begin(int c, int rows, cudaStream_t st);
    /// The current chunk's io set to `tokens` at positions pos0.. (`rows` of them): the MTP block's inputs.
    void stage_tokens(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// Its rows from RAM into the streams buffer (they went out after the pass before).
    void rows_in(int c, int rows, cudaStream_t st);
    /// Its rows back to RAM once the pass's block is through them.
    void rows_out(int c, int rows, cudaStream_t st);
    /// Before a pass over MoE layer l: its experts copied into the slots once the last pass is through them; then the
    /// stager reads `next` (-1: none).
    bool layer_begin(int l, int next, std::string& err);
    /// After the pass: the slots are free once `st` is through it.
    void layer_end(cudaStream_t st);

    /// {0, rows} and {0, its 128-row blocks} of the current chunk, for a dense MXFP8 product.
    const int32_t* bounds() const { return bounds_ + 2 * cur_; }
    const int32_t* blocks() const { return blk1_ + 2 * cur_; }
    /// y [rows][ld_y] = bf16(x) [rows][K] . w^T (w BF16 [n_out][K]) on cuBLAS.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);

    // ---- the routed experts of a run of chunks
    /// Chunks whose routed experts run together.
    int run_chunks() const { return run_chunks_; }
    /// Stash `which`'s choices [group rows][k] and weights, by row of the group (a choice of -1: the row's experts run
    /// with its chunk).
    int32_t* choices(int which) const { return stash_[which].ids; }
    float* weights(int which) const { return stash_[which].rw; }
    /// Its latent rows of run `run`: MXFP8 planes of run_rows() rows, by row of the run.
    void* latents(int which, int run) const { return stash_[which].latq + (size_t) run * lat_stride_; }
    int64_t run_rows() const { return (int64_t) run_chunks_ * rows_; }
    /// The routed experts of the pass's MoE layer over the `rows` rows of run `run` from stash `which` (group rows
    /// row0..) into pairs() [rows * k][n_latent] (row r * k + slot), once the layer's copies have landed.
    void experts(int which, int run, int64_t row0, int rows, cudaStream_t st);
    const float* pairs() const { return pairs_; }

    double wait_s() const { return wait_s_; }        ///< the launching thread's waits on the pack's reads
    uint64_t bytes_in() const { return bytes_in_; }  ///< expert bytes copied into the card
    int64_t cached() const { return cached_; }       ///< experts the stager copied from the OS file cache, not the drive
    int64_t missing() const { return missing_; }     ///< their pages that had to be read in first

private:
    void stager_start(int l);
    template <class A>
    void lay(int rows, int chunks, A&& a);

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    std::unique_ptr<prefill::Stager> stager_;
    std::vector<void*> bufs_;
    uint8_t* kv_stage_ = nullptr;   // [context][kv_row_bytes]
    bool in_head_ = false;          // the card's buffers are in the head's memory
    int rows_ = 0;
    int64_t group_ = 0;
    int stager_layer_ = -1;         // the MoE layer the stager reads
    void* blas_ = nullptr;
    uint16_t* xb_ = nullptr;
    int32_t *bounds_ = nullptr, *blk1_ = nullptr;   // [chunks][2] {0, rows} and {0, blocks}
    int32_t* gio_ = nullptr;        // [chunks][2 R]
    int32_t* gio_h_ = nullptr;      // pinned
    int32_t* b_h_ = nullptr;        // pinned [chunks][4]
    float* sbuf_[2] = {};           // the streams buffers, chunk c in c & 1
    float* rows_h_ = nullptr;       // pinned [group][kStreams][E]: the group's rows between passes
    core::KvArena rows_ram_;        // their RAM, unless the file source lent it: as many rows as the read has (back_rows)
    cudaStream_t in_ = nullptr, out_ = nullptr, copy_ = nullptr;
    cudaEvent_t in_done_[2] = {}, out_done_[2] = {}, computed_[2] = {}, gio_ev_ = nullptr, layer_done_ = nullptr;
    std::vector<cudaEvent_t> copied_;
    std::vector<unsigned char> resident_;   // a blob's pages in the OS file cache (mincore)
    int64_t cached_ = 0, missing_ = 0;   // [n_expert / kGroup]
    // the pass's experts
    struct Stash {
        int32_t* ids = nullptr;   // [group][k]
        float* rw = nullptr;      // [group][k]
        uint8_t* latq = nullptr;  // [runs] planes of run_rows() rows, lat_stride_ bytes apart
    } stash_[2];
    int run_chunks_ = 1;
    size_t lat_stride_ = 0;
    int32_t *ex_bounds_ = nullptr, *ex_tok_ = nullptr, *ex_dst_ = nullptr, *ex_exp_ = nullptr;   // a run's pairs sorted
    void* ex_sort_ = nullptr;
    float* pairs_ = nullptr;          // [run rows * k][n_latent]
    int32_t *pc_bounds_ = nullptr, *pc_blk_ = nullptr;   // [n_expert + 1] a piece's bounds and blocks
    float* pc_h_ = nullptr;           // [kPiece][n_ff_exp]
    void* pc_hq_ = nullptr;
    std::vector<unsigned long long> slots_;   // [n_expert] the loan's slots: expert e of the pass in slots_[e]
    uint64_t slot_bytes_ = 0;
    unsigned long long* tab_ = nullptr;      // [n_expert] the same, on the card
    int layer_ = -1;
    int cur_ = 0;   // the current chunk
    double wait_s_ = 0;
    uint64_t bytes_in_ = 0;
};

}  // namespace basalt::models::mistral5
