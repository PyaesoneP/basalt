// include/basalt/core/expert_slots.hpp - the RAM slots the experts read from the files land in.
//
// StagePool: blob-sized slots for the experts no cache holds.  A slot is reused only once kStageAge generations have
// passed since its blob was last asked for (a generation is a change of layer between two calls), so a pointer holds
// through the layer it was asked for and the next two.  A caller that keeps a layer's pointers uses them within that
// window (the CPU jobs of a layer end at its combine); a batch that spans layers reads the file ranges instead.
//
// AppCache (--direct-cache-gib): one arena cut into a region per blob size (a slot holds one blob of its size, so no
// layer pays for the largest one), an LRU list per region (head: newest), every read unbuffered.  A claim picks the
// oldest slot of the layer's region no blob is needed from any more.  The read-ahead reads predicted blobs into slots
// (`ahead_left` is a slot's chunks still being read: a slot with any is never claimed; `ahead` marks a slot no batch
// has asked for yet).  `lend` hands the lendable segment's bytes out whole between prompts.
//
// Timelines: the StagePool is the decode thread's alone.  The AppCache's map, LRU lists, slots and counters are under
// mutex(): the decode thread (a batch, blob(), lend) and the read-ahead worker (read_ahead) both take it; the caller
// takes it, at the points the methods below name.  The read-ahead threads touch only `ahead_left` (atomics) and the
// bytes of the slots they were given.
#pragma once

#include "basalt/core/expert_file_map.hpp"
#include "basalt/core/expert_read_plan.hpp"
#include "basalt/core/expert_readers.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace basalt::core {

class StagePool {
public:
    StagePool() = default;
    ~StagePool() { close(); }
    StagePool(const StagePool&) = delete;
    StagePool& operator=(const StagePool&) = delete;

    /// A slot holds blobs of up to `bytes` from now on (the largest blob seen).
    void hold(uint64_t bytes) { bytes_ = bytes_ > bytes ? bytes_ : bytes; }
    uint64_t blob_bytes() const { return bytes_; }
    /// The slot for `key`'s blob (of `layer`), its bookkeeping done; `fill` is set when its bytes must still be read.
    StageSlot* claim(int64_t layer, int64_t key, bool& fill);
    /// A claimed slot whose read failed holds nothing.
    void forget(StageSlot* s);
    /// Frees the slots (the blob size stays).
    void close();

private:
    std::vector<StageSlot> slots_;
    std::unordered_map<int64_t, size_t> of_;   ///< key -> the slot holding its blob
    int64_t layer_ = -1;
    uint64_t gen_ = 0;                          ///< advances at each layer change of a claim
    uint64_t bytes_ = 0;                        ///< the largest blob
};

/// The application cache's counters, for its log lines.
struct AppCacheStats {
    uint64_t hits = 0, misses = 0;              ///< a batch's claims
    uint64_t blob_hits = 0, blob_reads = 0;     ///< blob(): served from a slot, or read into a staging slot
    uint64_t ahead_issued = 0, ahead_used = 0, ahead_late = 0, ahead_cancelled = 0, ahead_unused = 0;
};

class AppCache {
public:
    static constexpr int kAheadReaders = 6;          ///< read-ahead threads: at most this many chunks in flight
    static constexpr int kAheadBesideNeeded = 4;     ///< read-ahead chunks in flight while a needed read is

    AppCache() = default;
    ~AppCache() { close(); }
    AppCache(const AppCache&) = delete;
    AppCache& operator=(const AppCache&) = delete;

    /// The cache's RAM, before init; 0: none.  `lend_bytes` more of it are a page-locked segment that `lend` hands
    /// out whole (the layer-major prompt rows): cache places between prompts.
    void want(uint64_t bytes, uint64_t lend_bytes) { want_ = bytes; lend_want_ = lend_bytes; }
    uint64_t wanted() const { return want_; }
    /// Allocates the slots for `map`'s blobs (nothing when none is wanted, `stage_bytes` is 0, or the files refuse
    /// unbuffered reads), and logs what it got.
    void init(const ExpertFileMap& map, uint64_t stage_bytes);
    /// Ends the read-ahead threads (their queued chunks dropped); the slots stay.
    void stop_ahead();
    /// Frees the slots; the read-ahead threads must have stopped.
    void close();

    bool on() const { return arena_ != nullptr; }
    uint64_t lend_bytes() const { return lend_bytes_; }   ///< the lendable segment's size (0: none)
    std::recursive_mutex& mutex() { return mu_; }

    // ---- under mutex()
    /// A hit moves the slot to the front of its LRU; a miss takes the oldest slot no blob of the last kStageAge
    /// layers is read from, and sets `fill`.  A generation is a change of layer between two needed claims (`count`):
    /// a read-ahead's claim for a later layer does not age the slots a layer in flight reads.
    StageSlot* claim(int64_t layer, int64_t key, bool& fill, bool count = true);
    /// The slot holding `key`'s blob, or -1.
    int find(int64_t key) const;
    StageSlot& slot(int i) { return slots_[(size_t) i]; }
    int slot_of(const StageSlot* s) const { return (int) (s - slots_.data()); }
    /// A claimed slot whose read cannot start holds nothing.
    void forget(StageSlot* s);
    /// Empties slot `sl` and makes it the oldest of its size: the next claim of that size takes it.
    void drop_to_oldest(int sl);
    /// Whether a read-ahead is still reading into slot `i` (no lock needed).
    bool being_read(int i) const { return ahead_left_ && ahead_left_[(size_t) i].load(std::memory_order_acquire) != 0; }

    /// The read-ahead threads, or nullptr before the first read-ahead.
    AheadReaders* ahead() { return ahead_.get(); }
    /// The read-ahead threads, started at the first call; they yield to the needed reads `busy` counts.
    AheadReaders& ahead_start(const std::atomic<int>* busy);
    /// Slot `sl` is being read ahead in `chunks` chunks.
    void ahead_issue(int sl, int chunks);
    /// Drops the queued read-aheads no batch can use any more (ahead_stale; a read already started is left to finish).
    void ahead_cancel(int64_t layer, const int32_t* experts, int n, int64_t n_expert);

    /// The lendable segment, page-locked at its first lend: false (nothing lent) when there is none, it is lent, it
    /// is smaller than `bytes`, or the driver refuses the lock.  No lock taken.
    bool lend_ready(uint64_t bytes);
    /// After lend_ready, with no batch read in flight: the segment's slots the bytes cover leave the LRU (no claim
    /// finds them) once no read lands in them.  Takes mutex().
    void* lend(uint64_t bytes);
    /// The lent slots come back empty at the oldest end.  Takes mutex().
    void return_lent();

    AppCacheStats stats;   ///< under mutex()

private:
    void lru_unlink(int i);
    void lru_push_front(int i);
    void lru_push_back(int i);

    uint64_t want_ = 0;                              ///< want()
    uint64_t lend_want_ = 0;                         ///< want(): the lendable segment
    uint8_t* arena_ = nullptr;
    std::vector<StageSlot> slots_;
    std::unordered_map<int64_t, size_t> of_;   ///< key -> the slot holding its blob
    int64_t layer_ = -1;
    uint64_t gen_ = 0;
    std::vector<int> lru_head_, lru_tail_;    ///< per size class
    std::vector<int> class_;                  ///< per layer: its size class
    std::unique_ptr<std::atomic<int>[]> ahead_left_;
    std::unique_ptr<AheadReaders> ahead_;
    uint8_t* lend_arena_ = nullptr;                  ///< the lendable segment (page-locked), its slots from `lend_first_` on
    uint64_t lend_bytes_ = 0;
    size_t lend_first_ = 0;
    bool lent_ = false;
    std::vector<int> lent_slots_;                    ///< the segment's slots the lent bytes cover
    bool lend_pinned_ = false;                       ///< page-locked at the first lend
    std::recursive_mutex mu_;   ///< the map, LRU and counters: a read_ahead() runs on another thread
};

}  // namespace basalt::core
