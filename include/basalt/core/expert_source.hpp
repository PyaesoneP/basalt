// include/basalt/core/expert_source.hpp - the expert pool's adapter to the host loop.
//
// `session_loop` publishes, per layer, the NORMED activation `x_f`, the ten routed expert ids and their router
// weights, and expects `k x n_embd` floats back.  This is the piece that turns those four things into an
// `ExpertPool::run` call; its one job is to get the CONTRACT between them right.
//
// THE CONTRACT, and each clause is a way to be wrong:
//
//   1. **`x_f` IS THE SAME PINNED BUFFER EVERY LAYER.**  Its ADDRESS never changes, so the `ActQ` cannot be
//      cached by pointer - a cache keyed on `x_f` would quantize layer 0 and reuse it for all the remaining
//      layers, which is a finite, plausible, completely wrong token.  There is no cache here at all: the
//      conversion is one pass over the activation, and a correct answer is worth more than the microseconds.
//   2. **THE POOL DOES NOT APPLY THE ROUTER WEIGHT.**  `moe_combine` sums
//      `w[i] * parts[i]` on the device.  `ExpertJob::weight` is a diagnostic field; setting it here would
//      apply the weight twice, which is invisible in a single layer and compounds over the model.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/hit_hook.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <cstddef>
#include <condition_variable>
#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {
struct ExpertLayout;
}

namespace basalt::core {

class PeerExperts;   // multi-GPU: the second GPU's expert tier (peer_experts.hpp)
class LoadPlan;

namespace detail {

/// Space for one resident expert, including padding before the next registration boundary.
inline uint64_t cache_complement_stride(uint64_t bytes, uint64_t alignment) {
    return bytes + (alignment - bytes % alignment) % alignment;
}

/// Sentinel used by the pure complement planner for a blob that remains in the mmap fallback.
inline constexpr uint64_t kNoCacheComplement = ~uint64_t{0};

/// Build compact offsets for experts absent from both the primary GPU cache and an optional second GPU tier.
/// Kept CPU-only so selection and byte accounting can be tested without initializing a GPU.
bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err);

/// Resolve one blob through the compact copy when present, otherwise preserve its exact mapped-file fallback.
const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback);

/// The resident RAM mode: which GPU-cache slots' experts are kept in RAM too.  The prompt path lends the cache's
/// LAST slots (from `lend_from` on; a short prompt lends only the last few), and a lent slot's expert is streamed
/// from RAM during the prompt and copied back into its slot after it.  `base_bytes` (every expert no slot holds)
/// must fit `budget`; slots are then added from the end down to `lend_from` while they still fit.  Returns the
/// first slot kept in RAM (`slot_bytes.size()` = none), or -1 when `base_bytes` alone exceeds `budget`.
int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from);

/// The resident RAM mode's room after `base_bytes`: the adaptive swaps' free places (`spare_bytes`) are placed first,
/// since without them no swap can run, and the lent slots then fill what is left (choose_resident_keep_from).
/// `spares_fit` says whether the places fit; when they do not, the slots get the whole budget.
int64_t choose_resident_room(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                             int64_t lend_from, uint64_t spare_bytes, bool& spares_fit);

/// A RAM budget's room for the prompt path's lend region and the free places after the complement: the budget itself
/// when it holds every expert of the complement (`complement_bytes`), so nothing is left to the files; otherwise 0,
/// and the budget keeps the hottest experts it holds with no lend region.
uint64_t budget_lend_room(uint64_t budget_bytes, uint64_t complement_bytes);

/// One move of the resident RAM copy's re-rank: `in` (outside the copy) takes `out`'s place in `layer`.
struct RerankMove { int32_t layer, in, out; };
/// The resident RAM copy's re-rank between requests, from the routing counts since the last one (`heat`, n_layers x
/// n_expert).  Per layer, the outside experts `movable` names (whole in the application cache) are paired hottest
/// first with the resident experts `resident` names, coldest first, while the outside one is routed at least
/// kRerankMinUses times and more than kRerankMargin times as often; the moves of all layers in the order of their
/// gain.  The caller applies them in that order until its budget is spent.
constexpr float kRerankMinUses = 2.0f, kRerankMargin = 3.0f;
std::vector<RerankMove> choose_rerank_moves(const std::vector<float>& heat, int64_t n_layers, int64_t n_expert,
                                            const std::function<bool(int64_t, int64_t)>& resident,
                                            const std::function<bool(int64_t, int64_t)>& movable);

/// The adaptive tier swapped `in` into a GPU slot and `out` out of it: `out` takes `in`'s place in the compact copy
/// (the caller copies out's bytes there).  False, and nothing changed, unless `in` is in the copy and `out` is not.
bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out);

/// A RAM region holding experts a shrunken VRAM cache gave up.  Its places live in the offset space after the
/// complement and the top-up region: `[base, base + bytes)`.
struct HomeRegion {
    uint64_t base = 0, bytes = 0;
    void* arena = nullptr;
    const uint8_t* device = nullptr;   ///< the mapped device alias when page-locked through the driver
    uint64_t locked = 0;               ///< bytes held in the working set (a malloc'd region)
    bool pinned = false;
};
/// The region holding the `bytes` at `off`, or -1.
int home_region_find(const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes);
/// Whether any expert's place lies in the region.
bool home_region_used(const HomeRegion& r, const std::vector<uint64_t>& offsets);

/// The application cache's slots for `budget` bytes: one size class per distinct page-rounded blob size, each layer in
/// its blob's class (`layer_class`), and the same number of slots per layer (`per_layer`), so a class holds
/// per_layer times its layers' count (`class_slots`, of `class_bytes` each).  False (outputs cleared) when a blob is
/// empty or the budget does not give every layer a slot.
bool make_direct_cache_plan(const std::vector<uint64_t>& layer_blob_bytes, uint64_t budget, std::vector<int>& layer_class,
                            std::vector<uint64_t>& class_bytes, std::vector<uint64_t>& class_slots, uint64_t& per_layer);

}  // namespace detail



/// The files the experts come from: the blobs, and (for the shared arena's fingerprint) the index and layout they
/// were converted with.
struct ExpertFiles {
    FileRange experts, index, layout;
    static ExpertFiles from(const ModelSources& s) {
        ExpertFiles f;
        f.experts = s.experts;
        f.index = s.dense_index;
        f.layout = s.experts_layout;
        return f;
    }
};

/// One range of a blob that the model file holds in pieces (EXL3: each role is a range of a checkpoint file): `bytes` at
/// `offset` of the open file `fd`, placed at byte `dst` of the blob.  `mapped` is the same range in the mapping, and
/// `direct` is an unbuffered descriptor of that file (-1 when the file system refuses one).
struct FilePiece {
    int fd = -1;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t dst = 0;
    const uint8_t* mapped = nullptr;
    int direct = -1;
    /// The file's unbuffered descriptor as it stands now: -1 once a read through it failed, so later pieces of the
    /// file read buffered instead of retrying a read the file system refuses. The pieces of one file share it; a
    /// reader takes `direct` from here, right before the read, rather than from a value a task captured earlier.
    /// Not const: a reader that fails a read through the descriptor demotes it here, once, for every piece.
    std::atomic<int>* direct_live = nullptr;
};

/// Reads the pieces of one blob (`n` ranges of one file) into `dst`.  The pieces are read as one span of the file: one
/// unbuffered read where `direct` is open, through a per-thread aligned buffer, and each piece is copied from it.  A
/// span the read cannot complete is copied from the mapping instead, and the call returns false.
bool read_file_pieces(const FilePiece* parts, int n, uint8_t* dst);

/// Where one routed expert's bytes come from.
///
/// The interface lets a test supply an in-memory source without a multi-GB artifact; the implementations are the
/// file-backed readers and the resident arena below.
class ExpertSource {
public:
    virtual ~ExpertSource() = default;

    /// The expert-layout blob for `(layer, expert)`, or nullptr if it cannot be produced.
    ///
    /// The pointer only has to stay valid until the next `blob()` call: with `h = 0` every expert is computed
    /// immediately and nothing is retained.  A CACHING source must return pointers into the cache, not into a
    /// reused staging buffer - otherwise the pool would read the next expert's bytes while computing this one.
    virtual const uint8_t* blob(int64_t layer, int64_t expert) = 0;
    /// `blob()` for `n` distinct experts of one layer, the reads left running: out[i] = blob(layer, experts[i]), final at
    /// once and valid as long as one `blob()` result of that layer; when `pending[i]` is set its bytes are there only
    /// once blob_wait(i) has returned.  A source that reads its blobs from a file reads them side by side.  Every
    /// pending blob is waited for before the next call.  False when any of them cannot be produced (its out[i] is null).
    virtual bool layer_blobs_start(int64_t layer, const int32_t* experts, int n, const uint8_t** out, bool* pending);
    /// Waits until blob i of the last layer_blobs_start() is read (at once when it was not pending).
    virtual void blob_wait(int i) { (void) i; }
    /// Whether blob i of the last layer_blobs_start() is read (no wait).
    virtual bool blob_ready(int i) { (void) i; return true; }

    /// Blobs touched, for the driver to report.  A source that does not count returns 0.
    virtual int64_t reads() const { return 0; }

    /// The blob of `(layer, expert)` when it sits in RAM already (no read, no count), else null.  Valid during a verify
    /// window: the places move only between windows.
    virtual const uint8_t* resident_blob(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return nullptr; }
    /// The blob of `(layer, expert)` when it is in memory now (`resident_blob`, or a source's own cache), else null;
    /// for a cache warm-up on another thread only: it never reads, waits or counts, and the bytes may be replaced
    /// under the caller (it only loads them).
    virtual const uint8_t* warm_blob(int64_t layer, int64_t expert) { return resident_blob(layer, expert); }

    /// Whether `blob(layer, expert)` lies in page-locked, CUDA-registered memory, so an asynchronous host-to-device
    /// copy can DMA it directly (no staging copy on the CPU).
    virtual bool pinned(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return false; }

    /// The DEVICE address of a pinned, mapped blob (the GPU can read it over PCIe), or null.
    virtual const uint8_t* device_alias(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return nullptr; }
    /// Changes whenever an expert's RAM place (so its `device_alias`) may have changed: a swap's exchange, a spare
    /// place landing or freed, a RAM home, the top-up.  The places move only between verify windows.
    virtual uint64_t places_generation() const { return 0; }
    /// A file-backed source: start reading this expert's pages now (it will be needed by the CPU); no-op elsewhere.
    virtual void prefetch(int64_t layer, int64_t expert) { (void) layer; (void) expert; }
    /// A file-backed source: queue the read of these experts' file pages now (a helper thread issues it, the caller
    /// does not wait), so a layer's CPU experts come off the disk together rather than one page fault at a time;
    /// no-op for an expert held in RAM and elsewhere.
    virtual void advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const { (void) layer; (void) ids; (void) n; }
    /// A source with an application cache: start reading these experts of a layer not yet routed (a prediction) into
    /// it, the caller not waiting; a later layer_blobs_start() of that layer finds them there, or waits for their
    /// read.  An expert held in RAM or the cache already is skipped; no-op elsewhere.
    virtual void read_ahead(int64_t layer, const int32_t* experts, int n) { (void) layer; (void) experts; (void) n; }
    /// A file-backed source: this expert lives in VRAM, so its pages need not stay in RAM - hand them back to the
    /// kernel (a later read re-reads the file; no result depends on it).  Returns the bytes released; 0 elsewhere.
    virtual uint64_t release(int64_t layer, int64_t expert) { (void) layer; (void) expert; return 0; }
    /// Whether the verify window may give the GPU a PCIe share of this layer's misses at all (each expert is still
    /// checked with `pinned`).  The arena answers per layer through its expert 0; the resident RAM mode's compact
    /// copy has no expert 0 when the GPU cache holds it, so it answers for the whole copy.
    virtual bool pcie_layer(int64_t layer) const { return device_alias(layer, 0) != nullptr; }
    /// Lends `bytes` of the source's own page-locked cache RAM (a layer-major prompt's rows), or nullptr when it has
    /// none that large or it is lent already.  Until `return_lent` the source neither reads nor writes those bytes; it
    /// gets them back as empty cache places, and the cache places past them keep their blobs.  No expert read may be in use while they are lent (a prompt, not decode).
    virtual void* lend(uint64_t bytes) { (void) bytes; return nullptr; }
    /// True when (layer, expert)'s blob is in RAM or already being read into it, so asking for it reads nothing more
    /// from the files (a source that holds every blob in RAM: always).
    virtual bool in_ram(int64_t layer, int64_t expert) { (void) layer; (void) expert; return true; }
    virtual void return_lent() {}

    /// Whether `blob(layer, expert)` is served from the mapped model file (not from a RAM copy): its bytes are at
    /// `offset` of the open file `fd`, so they can be read with pread.  False by default.
    virtual bool file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const {
        (void) layer; (void) expert; (void) fd; (void) offset; return false;
    }

    /// Whether the file holds `blob(layer, expert)` in pieces rather than one range (EXL3), or a mapped pack's blobs
    /// are read as pieces (with the application cache): fills `out` with its pieces and returns their count (3 roles, or
    /// the mapped pack's blob as 1); 0 otherwise.  Unlike blob(), the ranges name the file and not a staging slot, so a batch
    /// of them can be read after later blob() calls.
    virtual int file_pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const {
        (void) layer; (void) expert; (void) out; return 0;
    }

    /// The blob's bytes into `dst` (blob_bytes(layer) of them).
    virtual bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst);
    /// Asks the OS for these pairs' bytes ahead of the `blob` calls that read them.  False (nothing asked) by default.
    virtual bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
        (void) pairs; (void) n; return false;
    }
};

/// Queues in `reads` the copies of the pairs' blobs into the cache's slots (`slots[i]` for `pairs[i]`) on `device`: a
/// blob the source holds in the file is read with the pass, one held in RAM is copied from there after the pass's reads.
/// The cache counts the slots as filled.
bool plan_cache_slots(LoadPlan& reads, ExpertSource& src, ExpertCache& cache, int device, const std::pair<int32_t, int32_t>* pairs,
                      const int32_t* slots, int64_t n, std::string& err);

/// What the GPU computes in a verify window's layer, written by the pool (mapped host memory) right after the ring
/// and published before the CPU starts its own share.  Groups of entries that share a blob; the blob is a VRAM slot or
/// a pinned host blob read over PCIe.
struct GpuPlanSink {
    int32_t* counts = nullptr;             ///< [0] groups, [1] entries
    int32_t* start = nullptr;              ///< cap + 1
    int32_t* dst = nullptr;                ///< cap: the entry's row of parts (token * k + j)
    int32_t* tok = nullptr;                ///< cap: the entry's token
    unsigned long long* ptr = nullptr;     ///< cap: the group's blob, device address
    /// The PCIe share is a second list of groups - `ptr2[q]` is the blob's device alias in the mapped arena, `start2`
    /// indexes the same dst/tok entries - staged by a copy kernel inside the graph, then computed by the GPU.
    /// counts[0] = VRAM groups, counts[1] = all entries, counts[2] = PCIe groups.
    unsigned long long* ptr2 = nullptr;
    int32_t* start2 = nullptr;
    int64_t staging_cap = 0;
    int64_t cap = 0;
    void (*publish)(void* ctx) = nullptr;
    /// Raises flag B: the PCIe groups of this layer are planned and the graph may stage them.
    void (*staged)(void* ctx) = nullptr;
    void* ctx = nullptr;
    /// the window planned this layer on the device; ext_kind[i] is entry i's tier (0 CUDA0, 2 the peer, -1 the CPU).
    /// The pool then computes only the CPU entries, publishes no plan and launches no peer.
    const int32_t* ext_kind = nullptr;
    /// with ext_kind: entry i's routing weight (--route-skip-uncached reads it)
    const float* ext_w = nullptr;
};


/// **THE HITS, LAUNCHED AFTER THE MISSES ARE STAGED AND BEFORE `post[l]`.**  Same shape as `PoolFn` and for the
/// same reason: `session_loop` owns the ORDER and this owns the work, so the loop needs to know nothing about
/// expert caches.  Returns immediately when there are no hits, which is every layer until the cache is warm.
///
/// It must run AFTER the host has copied the misses into `parts_dev` (it writes into the same buffer, on rows
/// the CPU zeroed) and BEFORE `post[l]` (which reads it).  Both are stream-ordered on the loop's own stream.
void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k);
/// The pool half of the same decision; see `ExpertDispatch::is_hit`.

/// **A FILE-BACKED SOURCE: the experts section, memory-mapped, no cache.**
///
/// The experts section holds exactly `n_layers x n_expert` blobs of `BLOB` bytes, so the index is `layer * n_expert + expert`
/// with NO padding.  A mapping is therefore the whole implementation: the blob pointer is base plus a multiply, and
/// the page fault that follows is the read.
///
/// With enough RAM a warm OS page cache holds the whole file, so after the first token a read is a DRAM read, not a
/// disk read; the first token's reads come off the disk and are the cold-path cost.
///
/// IT IS NOT AN LRU, AN LFU OR A PREFETCHER: every read goes through the page cache.
class FileExpertSource : public ExpertSource {
public:
    FileExpertSource();
    ~FileExpertSource() override;
    FileExpertSource(const FileExpertSource&) = delete;
    FileExpertSource& operator=(const FileExpertSource&) = delete;

    /// Maps the model's `experts` section (a FileRange) and checks its size against the loaded expert layout.
    ///
    /// The size check is not a formality: a short file would fault at the END of a long sequence, and an over-long one
    /// means the file is not the one the geometry came from.  Refuses with the two numbers.
    bool open(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err);
    /// Pin a compact host mirror of experts absent from a fully filled static GPU cache. The mmap remains open as a
    /// fallback for later cache reloads. This is opt-in because the complement may still be a large allocation.
    ///
    /// The resident RAM mode (`--resident-experts`, `--resident-cpu-experts`):
    ///   - `pin`: page-locked and mapped (`cudaHostAlloc`), so the prompt path copies it by DMA and the verify window
    ///     may read a share of the misses over PCIe; when the driver refuses, ordinary memory locked in the working set
    ///     instead.  `pin = false` is ordinary pageable memory.
    ///   - `lend_from_slot` >= 0: the GPU-cache slots from there to the end are the prompt path's lend region; their
    ///     experts are kept in RAM too, from the last slot down, as far as `available RAM - headroom_bytes` allows (a
    ///     lent slot's expert is streamed during the prompt and copied back after it).
    ///   - the rest (the experts no slot holds) must fit that budget, or nothing is allocated and this returns false.
    ///
    /// `budget_bytes` > 0 (`--resident-budget-gib`): only as many of those experts as fit `budget_bytes`, taken in
    /// `rank` order (the expert profile: the hottest after the GPU cache's), are copied; the rest stay on the mapped
    /// files (the SSD tier).  No lend region then (a lent slot's expert is read from the files).
    /// `budget_bytes` = `kResidentWhatFits` is that path sized by the RAM alone (ram_tier_room of the available RAM and
    /// the headroom) - the soft --resident-experts mode's second try when the whole complement does not fit; false when
    /// not even one expert fits.
    static constexpr uint64_t kResidentWhatFits = ~0ull;
    bool pin_cache_complement(
        const ExpertCache& cache, std::string& err, bool pin = true,
        const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs = {}, int64_t lend_from_slot = -1,
        uint64_t headroom_bytes = 8ull << 30, uint64_t budget_bytes = 0,
        const std::vector<std::pair<int32_t, int32_t>>* rank = nullptr);
    /// pin_cache_complement in two steps, for a start's one pass: the copy is allocated and laid out and its reads are
    /// queued in `reads` (complement_ready() is true, blob() points at where each expert lands); a step of `reads` pins
    /// it once they have landed, before the pass copies from it, and finish_complement() reports it (`unbuffered`: the
    /// pass read around the file cache).
    bool plan_cache_complement(
        LoadPlan& reads, const ExpertCache& cache, std::string& err, bool pin = true,
        const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs = {}, int64_t lend_from_slot = -1,
        uint64_t headroom_bytes = 8ull << 30, uint64_t budget_bytes = 0,
        const std::vector<std::pair<int32_t, int32_t>>* rank = nullptr, bool allow_empty = false);
    bool finish_complement(bool unbuffered, std::string& err);
    /// The bytes of a planned copy its step registers with the driver once its reads have landed (0 when there is none
    /// or it is registered): a tier sized before then leaves their mapping free (pin_mapping_bytes).
    uint64_t pin_pending() const;
    void close();

    bool mapped() const { return base_ != nullptr; }
    int64_t blobs() const { return blobs_; }
    uint64_t pinned_bytes() const { return complement_pinned_ ? complement_pin_limit_ : 0; }
    uint64_t resident_bytes() const { return complement_bytes_; }
    bool complement_pinned() const { return complement_pinned_; }
    bool complement_ready() const { return complement_ready_; }
    uint64_t locked_bytes() const { return complement_locked_; }
    /// SLEEP and WAKE: the RAM copy's registration with the driver.  `unpin_complement` drops it, so a process
    /// checkpoint does not map the whole copy into every context again on restore; false (nothing changed) when the
    /// copy is allocation-pinned or not one registered range read at its host addresses. `repin_start` registers it again at the same
    /// addresses, about 1 GiB at a time on `threads` threads in address order; `repin_wait(p, n)` waits until
    /// [p, p + n) is registered (false once a registration was refused); `repin_finish` waits for all of it.
    bool unpin_complement(std::string& err);
    bool complement_unpinned() const { return unpinned_; }
    void repin_start(int threads);
    bool repin_wait(const void* p, uint64_t n) const;
    bool repin_finish(std::string& err);
    /// Lend-region slots whose experts the compact copy holds (the last ones of the cache).
    int64_t resident_lent_slots() const { return complement_lent_slots_; }

    // ---- the resident RAM mode and the adaptive tier.  A swap puts `in` (held here) into a GPU slot and evicts
    // `out` (held only by that slot).  Before the slot is overwritten the caller copies it back into an exchange
    // buffer and calls `stage_exchange`: `out` is then read from that buffer, and `in` still from here (the CPU
    // computes both until the swap lands).  Once the slot copy has landed, `commit_exchanges` moves `out` into
    // `in`'s place, so the copy keeps holding exactly the experts the GPU does not - with no read of the file.
    /// Whether the compact copy holds `(layer, expert)`.
    bool has_resident(int64_t layer, int64_t expert) const;
    /// Whether `(layer, expert)` sits in the region added after the load (the RAM top-up) rather than the loaded copy.
    bool resident_in_top_up(int64_t layer, int64_t expert) const;
    /// Host room for `n` evicted blobs (page-locked when possible).  Idempotent for the same or a smaller `n`.
    bool reserve_exchanges(int64_t n, std::string& err);
    int64_t exchange_capacity() const { return xstage_cap_; }
    uint8_t* exchange_buffer(int64_t q) const;
    /// Requires `has_resident(layer, in)`, `!has_resident(layer, out)` and `exchange_buffer(q)` holding out's blob.
    bool stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q);
    /// After the GPU copies of every staged swap have landed.  Returns how many exchanges were applied.
    int64_t commit_exchanges();
    /// The copies of `commit_exchanges` ahead of it (it then only moves the bookkeeping), at most `max_bytes` per call
    /// (true once all are done): once every staged `in` is in its GPU slot and resident there, so nothing reads its
    /// place here any more.
    bool copy_exchanges(uint64_t max_bytes);
    bool exchanges_staged() const { return !staged_.empty(); }
    int64_t exchanges() const { return exchanges_; }
    // ---- free places in the compact copy instead of exchange buffers.  `set_spares` (before pin_cache_complement)
    // appends n blob-sized places to it.  A swap's evicted expert is copied by DMA from its GPU slot straight into a
    // free place (`spare_take`), becomes the copy's (`spare_land`) once that copy has landed, and the incoming expert's
    // place joins the free ones (`spare_release`) once it is resident on the GPU: no host copy, no exchange buffer.
    // Call between verify windows (the pool reads the offsets during one).
    void set_spares(int64_t n) { spares_want_ = n; }
    int64_t spares_free() const { return (int64_t) spare_free_.size(); }
    /// A free place for `layer`'s blob (its host address; `off` its offset), or nullptr.
    uint8_t* spare_take(int64_t layer, uint64_t& off);
    /// `out` (held by no place) is read from the place at `off` from now on.
    bool spare_land(int64_t layer, int64_t out, uint64_t off);
    /// `in`'s place is free (it is resident on the GPU now).
    bool spare_release(int64_t layer, int64_t in);
    /// The re-rank's move (choose_rerank_moves), between requests with no reader running: `in`, whole in an
    /// application-cache slot and not in the RAM copy, takes `out`'s place there.  The slot's bytes are copied into the
    /// place, `out` leaves RAM (its next use reads the files) and the slot goes back to the cache empty, the next of
    /// its size to be claimed.  Returns the bytes copied; 0, changing nothing, when `out` is not in the copy or `in`
    /// is not whole in the cache.
    uint64_t rerank_swap(int64_t layer, int64_t in, int64_t out);
    /// Whether the application cache is on (--direct-cache-gib): the re-rank's moves come out of it.
    bool app_cache_on() const { return direct_on(); }
    /// A place `spare_take` gave, unused.
    void spare_return(int64_t layer, uint64_t off);
    /// After loading, before any reader runs: keeps more experts in RAM, in a second region placed after the first
    /// in the offset space, hottest first (`rank`) as far as ram_tier_room of the available RAM and the reserve allows,
    /// less the file cache's floor (set_file_cache) while experts stay in the file.
    /// `skip(l, e)` names experts a GPU holds.  Returns the bytes added (0: nothing done); `count` gets the experts.
    uint64_t top_up(const std::vector<std::pair<int32_t, int32_t>>& rank,
                    const std::function<bool(int32_t, int32_t)>& skip, bool pin, int64_t& count);
    // ---- RAM homes for the experts a shrinking VRAM cache gives up (--vram-elastic in the resident mode).  The
    // caller asks for homes (`homes_take`: one region, refused with `err` when the RAM budget cannot hold it), copies
    // each expert from its slot into `dst[k]`, waits for the copies, and calls `homes_commit`: the experts are then
    // read from RAM like the compact copy's.  `homes_abort` drops an uncommitted take.  When an expert goes back
    // into a slot, `home_release` frees its place (false when its copy is not in a home region); `homes_reclaim`
    // returns the regions no expert uses to the OS.  Only on the main thread between requests, with no swap in flight
    // and no pool, keep-alive or read-ahead thread reading `blob()`; the place space only grows (a freed region's
    // places are not reused).
    bool homes_take(const std::vector<std::pair<int32_t, int32_t>>& experts, std::string& err, std::vector<uint8_t*>& dst);
    void homes_commit();
    void homes_abort();
    bool home_release(int64_t layer, int64_t expert);
    uint64_t homes_reclaim();
    /// Moves the experts still in homes into fresh regions and frees the old ones (net bytes freed; 0 when it would
    /// free less than a region or the RAM cannot take the copy).  Only with no exchange in flight.
    uint64_t homes_compact();
    uint64_t homes_bytes() const;
    /// RAM above the reserve that a take leaves free (the engine's later allocations).
    void set_homes_reserve(uint64_t bytes) { homes_reserve_ = bytes; }
    /// The shape of the file cache the experts left in the file read through: the top-up leaves its floor free.
    void set_file_cache(const FileCache& c) { file_cache_ = c; }
    /// The application expert cache's RAM (--direct-cache-gib), before open(); 0: none.
    /// `lend_bytes` more of it are a page-locked segment that `lend` hands out whole (the layer-major prompt rows):
    /// cache places between prompts.
    void set_direct_cache(uint64_t bytes, uint64_t lend_bytes = 0) { direct_want_ = bytes; lend_want_ = lend_bytes; }
    void* lend(uint64_t bytes) override;
    uint64_t lend_bytes() const { return lend_bytes_; }   ///< the lendable segment's size (0: none)
    bool in_ram(int64_t layer, int64_t expert) override;
    void return_lent() override;
    /// Debug: whether `bytes` equal the expert's bytes in the model files.
    bool equals_file(int64_t layer, int64_t expert, const uint8_t* bytes) const;
    /// With the compact copy ready: blobs read from the mapped file since (what the plain mmap mode may read from
    /// the SSD).  0 in a steady resident mode; lend-region experts that did not fit the RAM count here.
    int64_t file_reads() const { return file_reads_.load(std::memory_order_relaxed); }
    /// CS-T per-tier counters: blobs served from the RAM copy, and the bytes read from the mapped files (the blobs
    /// `file_reads` counts, plus the prompt path's copies of them).
    int64_t ram_reads() const { return ram_reads_.load(std::memory_order_relaxed); }
    uint64_t file_read_bytes() const { return file_read_bytes_.load(std::memory_order_relaxed); }
    /// Every expert's bytes (n_layers x n_expert blobs).
    uint64_t expert_bytes() const;
    /// Asks the OS for these pairs' blobs ahead (platform::advise_willneed).  False when read-ahead is off, or before
    /// `open`.
    bool advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const override;

    const uint8_t* blob(int64_t layer, int64_t expert) override;
    /// EXL3: the blobs the files hold are staged, then their roles are read by the reader threads side by side
    /// (through the file cache, as blob()'s copy from the mapping is).
    bool layer_blobs_start(int64_t layer, const int32_t* experts, int n, const uint8_t** out, bool* pending) override;
    void blob_wait(int i) override;
    bool blob_ready(int i) override;
    void read_ahead(int64_t layer, const int32_t* experts, int n) override;
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const override;
    const uint8_t* warm_blob(int64_t layer, int64_t expert) override;
    void advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const override;
    bool pinned(int64_t layer, int64_t expert) const override;
    bool file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const override;
    int file_pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    uint64_t places_generation() const override { return places_gen_; }
    bool pcie_layer(int64_t layer) const override;
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    /// Blobs touched, for the driver to report.  With `h = 0` this is `48 * k` per token and the number is only
    /// interesting once Phase 3 makes it not so.
    int64_t reads() const override { return reads_; }

private:
    struct AdviseWorker;
    mutable std::unique_ptr<AdviseWorker> advise_worker_;
    mutable std::once_flag advise_once_;
    const uint8_t* mapped_blob(int64_t layer, int64_t expert) const;
    /// The blob's bytes from the mapped file into `dst`.
    bool copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const;
    /// The EXL3 blob's three roles as file ranges, in blob order (3 of them), or 0 for an index out of range.  The roles
    /// lie one after another in the blob; the bytes after them are its padding (under 256 B).  A contiguous blob of a
    /// mapped pack gives three too once the application cache is on (its thirds, one after another in the file), so
    /// the cache reads it as it reads an EXL3 one; else 0.
    int pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const;
    /// The blobs not held in RAM are read as file pieces into the application cache or the staging slots (EXL3, or a
    /// mapped pack with the cache on), not touched in the mapping.
    bool reads_pieces() const { return !ext_maps_.empty() || (base_ != nullptr && plain_direct_ >= 0 && direct_on()); }
    /// The EXL3 blobs are assembled into a pool of blob-sized slots: `blob()` returns the slot that holds the (layer,
    /// expert) blob.  A slot is reused only once `kStageAge` generations have passed since its blob was last asked for
    /// (a generation is a change of layer between two calls), so a pointer holds through the layer it was asked for and
    /// the next two.  A caller that keeps a layer's pointers uses them within that window (the CPU jobs of a layer end
    /// at its combine); a batch that spans layers reads the file ranges (file_pieces) instead.
    struct StageSlot { uint8_t* data = nullptr; int64_t key = -1; uint64_t gen = 0; int prev = -1, next = -1; int cls = 0; bool ahead = false; };
    // ---- the application cache (BASALT_DIRECT_CACHE_GIB): one arena cut into a region per blob size (a slot holds one
    // blob of its size, so no layer pays for the largest one), an LRU list per region (head: newest), misses read
    // unbuffered.  direct_claim picks the oldest slot of the layer's region no blob is needed from any more.
    uint8_t* direct_arena_ = nullptr;
    std::vector<StageSlot> direct_slots_;
    std::unordered_map<int64_t, size_t> direct_of_;
    int64_t direct_layer_ = -1;
    uint64_t direct_gen_ = 0;
    StageSlot* direct_claim(int64_t layer, int64_t expert, bool& fill, bool count = true);
    // ---- read-ahead (read_ahead): a predicted blob is read into its cache slot by the ahead readers; `ahead_left_`
    // is the slot's chunks still being read (a slot with any is never claimed), `ahead` marks a slot no batch has
    // asked for yet.  A batch that meets a slot still being read waits for it (ahead_slot_ maps its blob index).
    struct AheadReaders;
    std::unique_ptr<AheadReaders> ahead_readers_;
    std::atomic<int> demand_busy_{0};   ///< needed reads in flight (RoleReaders), which the read-ahead yields to
    std::recursive_mutex direct_mu_;   ///< the cache's map, LRU and counters: a read_ahead() runs on another thread
    std::unique_ptr<std::atomic<int>[]> ahead_left_;
    std::vector<int> ahead_slot_;   ///< per blob of the last batch: the cache slot a read-ahead is filling, or -1
    uint64_t ahead_issued_ = 0, ahead_used_ = 0, ahead_late_ = 0, ahead_cancelled_ = 0, ahead_unused_ = 0;
    static constexpr int kAheadReaders = 6;          ///< read-ahead threads: at most this many chunks in flight
    static constexpr int kAheadBesideNeeded = 2;     ///< read-ahead chunks in flight while a needed read is
    static constexpr uint64_t kAheadChunk = 512u << 10;   ///< a read-ahead chunk: a needed read waits behind no more
    /// Drops the queued read-aheads no batch can use any more: those of layers up to `layer` that the batch's
    /// `experts` do not name (a read already started is left to finish).
    void ahead_cancel(int64_t layer, const int32_t* experts, int n);
    std::vector<int> lru_head_, lru_tail_;    ///< per size class
    std::vector<int> direct_class_;           ///< per layer: its size class
    uint64_t direct_hits_ = 0, direct_misses_ = 0, direct_blob_hits_ = 0, direct_blob_reads_ = 0;
    void lru_unlink(int i);
    void lru_push_front(int i);
    void lru_push_back(int i);
    bool direct_on() const { return direct_arena_ != nullptr; }
    void direct_init();
    static constexpr uint64_t kStageAge = 3;
    /// The reader threads of layer_blobs_start().
    static constexpr int kRoleReaders = 8;
    static constexpr int kDirectChunks = 3;   ///< unbuffered chunks one expert's span is read in
    std::vector<StageSlot> stage_;
    std::unordered_map<int64_t, size_t> stage_of_;   ///< (layer, expert) -> the slot holding its blob
    int64_t stage_layer_ = -1;
    uint64_t stage_gen_ = 0;                         ///< advances at each layer change of `blob()`
    uint64_t stage_bytes_ = 0;                       ///< the largest blob
    uint64_t direct_want_ = 0;                       ///< set_direct_cache
    uint64_t lend_want_ = 0;                         ///< set_direct_cache: the lendable segment
    uint8_t* lend_arena_ = nullptr;                  ///< that segment (page-locked), its slots from `lend_first_` on
    uint64_t lend_bytes_ = 0;
    size_t lend_first_ = 0;
    bool lent_ = false;
    std::vector<int> lent_slots_;                    ///< the segment's slots the lent bytes cover
    bool lend_pinned_ = false;                       ///< page-locked at the first lend
    const uint8_t* staged_blob(int64_t layer, int64_t expert);
    /// The slot for (layer, expert)'s blob, its bookkeeping done; `fill` is set when its bytes must still be read.
    StageSlot* stage_claim(int64_t layer, int64_t expert, bool& fill);
    /// The threads that read a layer's staged roles side by side (layer_blobs_start()); started at the first batch.
    struct RoleReaders;
    std::unique_ptr<RoleReaders> role_readers_;
    // ---- EXL3 packs (expert layout v8): the experts stay in the checkpoint's safetensors files, read in place.
    // Maps every file the layout's index names; a blob is then its three roles' ranges, one after another, and
    // there is no contiguous blob in any file (mapped_blob stays null).  Linux only, like the packs.
    bool open_extents(std::string& err);
    /// The host address of role `r` (0 gate, 1 up, 2 down) of `(layer, expert)` and its bytes, or nullptr.
    const uint8_t* ext_role(int64_t layer, int64_t expert, int r, uint64_t& bytes) const;
    struct ExtMap {
        platform::MappedFile view;
        int fd = -1;
        int direct = -1;   ///< an unbuffered descriptor of the same file, or -1
        /// `direct` as the readers see it: -1 once a read through the descriptor failed. Shared with the pieces cut
        /// from this file, so a demotion stops every later task, not only the one that failed.
        std::shared_ptr<std::atomic<int>> direct_live;
        const uint8_t* base = nullptr;
        uint64_t bytes = 0;
    };
    std::vector<ExtMap> ext_maps_;   ///< non-empty = the in-place mode (base_ stays null then)
    static constexpr uint64_t kNoComplement = detail::kNoCacheComplement;
    std::atomic<uint64_t> file_us_{0};
    std::atomic<int64_t> ram_reads_{0};
    std::atomic<uint64_t> file_read_bytes_{0};
    platform::MappedFile view_;               ///< the mapped experts; base_ is its first byte
    const uint8_t* base_ = nullptr;
    uint64_t file_off_ = 0;                   ///< where the experts start in the mapped file
    int64_t blobs_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    uint64_t mapped_bytes_ = 0;
    std::vector<uint64_t> layer_offsets_, layer_blob_bytes_;
    void* complement_arena_ = nullptr;
    const uint8_t* complement_host_ = nullptr;
    RamAllocation complement_allocation_;
    const uint8_t* complement_device_ = nullptr;
    std::vector<uint64_t> complement_slice_at_;
    std::vector<const uint8_t*> complement_slice_dev_;
    uint64_t complement_bytes_ = 0;
    // the top-up region: offsets from complement_bytes_ on lie in it
    void* top_arena_ = nullptr;
    const uint8_t* top_device_ = nullptr;
    uint64_t top_bytes_ = 0, top_locked_ = 0;
    bool top_pinned_ = false;
    std::vector<detail::HomeRegion> homes_;
    uint64_t homes_reserve_ = 0;
    FileCache file_cache_;
    bool exchange_live() const;   // a staged exchange's buffer is still read in place of a slot
    uint64_t homes_next_ = 0;   // the next region's base (0: none yet)
    std::vector<std::pair<size_t, uint64_t>> homes_pending_;   // (expert index, place) of an uncommitted take
    uint64_t homes_start() const { return complement_bytes_ + top_bytes_; }
    /// The host address of a blob of `bytes` at offset `off` (either region), or nullptr.
    const uint8_t* host_at(uint64_t off, uint64_t bytes) const;
    std::vector<uint64_t> complement_offsets_;
    bool complement_pinned_ = false;
    bool unpinned_ = false;                   ///< SLEEP dropped the copy's registration; WAKE puts it back
    std::vector<uint64_t> pin_units_;         ///< registered again in these ranges: starts into the arena, then the end
    std::unique_ptr<std::atomic<int>[]> pin_state_;   ///< per range: 0 waiting, 1 registered, 2 refused
    std::atomic<size_t> pin_next_{0};
    std::vector<std::thread> pin_threads_;
    void repin_join();
    void unregister_complement();
    bool complement_partial_ = false;         ///< CS-T: only the first complement_pin_limit_ bytes are registered
    uint64_t complement_pin_limit_ = 0;
    uint64_t complement_lock_off_ = 0;        ///< the working-set lock covers [lock_off, lock_off + locked)
    bool complement_ready_ = false;
    uint64_t complement_locked_ = 0;          ///< bytes held in the working set (pin refused)
    int64_t complement_lent_slots_ = 0;
    /// What finish_complement needs of plan_cache_complement's choices once the reads have landed.
    struct PendingComplement {
        double reg_s = 0;
        bool pinned_ok = false;
        std::string note;
        bool pin = false;
        std::chrono::steady_clock::time_point pin_t0{};
        double alloc_s = 0;
        uint64_t read_bytes = 0;
        bool lend = false;
        int64_t n_slots = 0, lend_from_slot = -1;
        size_t additional_gpu = 0;
        bool pin_after_reads = false;   ///< pinned or locked once the reads have landed
        bool register_arena = false;    ///< by a registration with the driver (else a working-set lock)
        std::vector<uint64_t> bounds;   ///< where a refused registration may be cut
    } pending_complement_;
    /// Pins the landed copy: registered (mapped) where the driver takes it, the rest locked in the working set.
    void pin_landed_complement();
    /// Frees a copy whose reads failed.
    void release_complement();
    std::vector<const uint8_t*> override_;    ///< staged exchanges: an evicted expert read from its exchange buffer
    struct Exchange { size_t in, out; int64_t q; uint64_t bytes; };
    std::vector<Exchange> staged_;
    bool xcopied_ = false;   // copy_exchanges finished staged_
    uint64_t xcopy_at_ = 0;  // copy_exchanges' progress through staged_ (bytes)
    uint8_t* xstage_ = nullptr;               ///< exchange buffers, `xstage_cap_ x xstage_blob_`
    bool xstage_pinned_ = false;
    int64_t xstage_cap_ = 0;
    uint64_t xstage_blob_ = 0;
    int64_t exchanges_ = 0;
    uint64_t places_gen_ = 0;   ///< places_generation
    int64_t spares_want_ = 0;
    std::vector<std::pair<uint64_t, uint64_t>> spare_free_;   // (offset, bytes) of free places
    std::atomic<int64_t> file_reads_{0};
    int64_t reads_ = 0;
    int fd_ = -1;
    std::string path_;   ///< the mapped file, which the bulk reads open unbuffered
    /// A mapped pack with the application cache: an unbuffered descriptor of `path_` (-1 otherwise), and its state as
    /// the readers see it (ExtMap::direct_live).
    int plain_direct_ = -1;
    std::shared_ptr<std::atomic<int>> plain_direct_live_;
};

// ================================ THE RESIDENT ARENA ================================
//
// A mapped file's pages are file-backed, and file-backed pages are exactly the ones the OS drops from the standby list
// when it wants memory.  The expert stream then re-faults from disk, and the engine's rate depends on whether the
// cache happens to hold the experts section.
//
// This class reads the experts section into a `PinnedArena` once at startup, so the expert stream comes from anonymous
// memory the OS has no cheaper reason to evict.  `PinnedArena` also tries `cudaHostRegister`, which the GPU needs for
// the cache fills and the CPU/PCIe miss split - but registration is best-effort and reported, not assumed.
class ArenaExpertSource : public ExpertSource {
public:
    ArenaExpertSource() = default;
    ~ArenaExpertSource() override;
    ArenaExpertSource(const ArenaExpertSource&) = delete;
    ArenaExpertSource& operator=(const ArenaExpertSource&) = delete;

    /// Allocates and loads the model's `experts` section.  Prints nothing; the caller reports `note()` and the load
    /// rate, because those are the two numbers that say whether the arena is the one that was asked for.
    bool open(const ExpertFiles& files, int64_t n_layers, int64_t n_expert, int threads, std::string& err,
              const std::string& shared_arena_file = {});
    void close();

    bool mapped() const { return base_ != nullptr; }
    int64_t blobs() const { return blobs_; }
    const uint8_t* blob(int64_t layer, int64_t expert) override;
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const override;
    int64_t reads() const { return reads_; }
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    void prefetch(int64_t layer, int64_t expert) override;
    uint64_t release(int64_t layer, int64_t expert) override;

    /// What backing was obtained and why, for the startup print.  "The engine adapts to the machine it is on" is
    /// only true if the engine says what it got.
    const std::string& note() const { return note_; }
    /// set by `open` when the RAM available is less than the arena needs (a recommendation; it still loads)
    const std::string& ram_warning() const { return ram_warning_; }
    double load_gib_per_second() const { return gib_per_s_; }

private:
    void* arena_ = nullptr;          ///< the PinnedArena, owned
    platform::MappedFile map_;       ///< the arena file, mapped read-only (not the PinnedArena)
    std::vector<const uint8_t*> dev_slice_;   ///< device alias of each registered slice (or of the whole range)
    uint64_t slice_bytes_ = 0;
    const uint8_t* base_ = nullptr;
    int64_t blobs_ = 0;
    int64_t n_expert_ = 0;
    int64_t reads_ = 0;
    std::string note_;
    std::string ram_warning_;
    double gib_per_s_ = 0.0;
    uint64_t pinned_bytes_ = 0;
};

}  // namespace basalt::core
