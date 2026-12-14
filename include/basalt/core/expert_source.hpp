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
#include "basalt/core/expert_file_map.hpp"
#include "basalt/core/expert_slots.hpp"
#include "basalt/core/resident_copy.hpp"
#include "basalt/core/file_piece.hpp"
#include "basalt/core/expert_tier_plans.hpp"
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
    void close();

    /// The RAM copy of the experts the GPUs do not hold (the resident mode) and its moves.
    ResidentCopy& ram() { return ram_; }
    const ResidentCopy& ram() const { return ram_; }

    bool mapped() const { return map_.base() != nullptr; }
    int64_t blobs() const { return map_.blobs(); }
    /// The re-rank's move (choose_rerank_moves), between requests with no reader running: `in`, whole in an
    /// application-cache slot and not in the RAM copy, takes `out`'s place there.  The slot's bytes are copied into the
    /// place, `out` leaves RAM (its next use reads the files) and the slot goes back to the cache empty, the next of
    /// its size to be claimed.  Returns the bytes copied; 0, changing nothing, when `out` is not in the copy or `in`
    /// is not whole in the cache.
    uint64_t rerank_swap(int64_t layer, int64_t in, int64_t out);
    /// Whether the application cache is on (--direct-cache-gib): the re-rank's moves come out of it.
    bool app_cache_on() const { return cache_.on(); }
    /// The application expert cache's RAM (--direct-cache-gib), before open(); 0: none.
    /// `lend_bytes` more of it are a page-locked segment that `lend` hands out whole (the layer-major prompt rows):
    /// cache places between prompts.
    void set_direct_cache(uint64_t bytes, uint64_t lend_bytes = 0) { cache_.want(bytes, lend_bytes); }
    void* lend(uint64_t bytes) override;
    uint64_t lend_bytes() const { return cache_.lend_bytes(); }   ///< the lendable segment's size (0: none)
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
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const override { return ram_.resident_blob(layer, expert); }
    const uint8_t* warm_blob(int64_t layer, int64_t expert) override;
    void advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const override;
    bool pinned(int64_t layer, int64_t expert) const override { return ram_.pinned(layer, expert); }
    bool file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const override;
    int file_pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override { return ram_.device_alias(layer, expert); }
    uint64_t places_generation() const override { return ram_.places_generation(); }
    bool pcie_layer(int64_t layer) const override { return ram_.pcie_layer(layer); }
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    /// Blobs touched, for the driver to report.  With `h = 0` this is `48 * k` per token and the number is only
    /// interesting once Phase 3 makes it not so.
    int64_t reads() const override { return reads_; }

private:
    ExpertFileMap map_;   ///< the expert files and the geometry
    ResidentCopy ram_{map_};   ///< the RAM copy (reads the geometry from map_)
    struct AdviseWorker;
    mutable std::unique_ptr<AdviseWorker> advise_worker_;
    mutable std::once_flag advise_once_;
    /// The blobs not held in RAM are read as file pieces into the application cache or the staging slots (EXL3, or a
    /// mapped pack with the cache on), not touched in the mapping.
    bool reads_pieces() const { return map_.in_place() || (map_.base() != nullptr && map_.plain_direct() >= 0 && cache_.on()); }
    StagePool stage_;   ///< the staging slots of the blobs no cache holds
    AppCache cache_;    ///< the application cache (--direct-cache-gib) and its read-ahead
    /// A batch that meets a slot the read-ahead is still reading waits for it: per blob of the last batch, that slot, or -1.
    std::vector<int> ahead_slot_;
    std::atomic<int> demand_busy_{0};   ///< needed reads in flight (RoleReaders), which the read-ahead yields to
    /// The reader threads of layer_blobs_start().
    static constexpr int kRoleReaders = 8;
    const uint8_t* staged_blob(int64_t layer, int64_t expert);
    /// The threads that read a layer's staged roles side by side (layer_blobs_start()); started at the first batch.
    std::unique_ptr<RoleReaders> role_readers_;
    std::atomic<uint64_t> file_us_{0};
    std::atomic<int64_t> ram_reads_{0};
    std::atomic<uint64_t> file_read_bytes_{0};
    std::atomic<int64_t> file_reads_{0};
    int64_t reads_ = 0;
};

}  // namespace basalt::core
