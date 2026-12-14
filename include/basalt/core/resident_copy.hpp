// include/basalt/core/resident_copy.hpp - the RAM copy of the experts the GPUs do not hold, and its moves.
//
// The resident mode keeps the experts no GPU slot holds in one compact RAM region (the complement), placed by
// offset: an expert's place is complement_offsets[layer x n_expert + expert], or kNoComplement when it is read from
// the files.  The offset space continues past the complement into the top-up region (experts added after the load)
// and then the home regions (experts a shrinking VRAM cache gave up).  Its moves keep it holding exactly the experts
// the GPUs do not: the adaptive tier's exchanges and free places (spares), the re-rank's place takes, and the homes.
//
// Timelines: planned, pinned, topped up, moved and closed on the thread that owns the source, between requests or
// between verify windows; the pool, the keep-alive and the read-ahead threads only read places (host_at and the
// lookups below) while no move runs.  The repin threads (repin_start) register ranges of the copy and publish each
// range's state through an atomic; repin_wait reads it from the decode thread.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_file_map.hpp"
#include "basalt/core/expert_tier_plans.hpp"
#include "basalt/core/ram_load.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

class LoadPlan;

class ResidentCopy {
public:
    explicit ResidentCopy(const ExpertFileMap& map) : map_(map) {}
    ~ResidentCopy() { close(); }
    ResidentCopy(const ResidentCopy&) = delete;
    ResidentCopy& operator=(const ResidentCopy&) = delete;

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

    /// Frees the copy, its regions and its exchange buffers (the free places, the reserve and the file cache's shape
    /// stay set).
    void close();

    // ---- lookups for the source
    /// Whether the copy holds expert `index` (layer x n_expert + expert); the caller checks complement_ready().
    bool in_copy(size_t index) const { return complement_offsets_[index] != kNoComplement; }
    /// Expert `index`'s bytes (`bytes` of them) in the copy, or nullptr.
    const uint8_t* copy_at(size_t index, uint64_t bytes) const {
        return complement_offsets_[index] != kNoComplement ? host_at(complement_offsets_[index], bytes) : nullptr;
    }
    /// A staged exchange's buffer read in place of expert `index`, or nullptr.
    const uint8_t* staged_at(size_t index) const { return override_.empty() ? nullptr : override_[index]; }
    /// Whether expert `index` is read from RAM (the copy or a staged exchange), not from the files.
    bool held(size_t index) const { return in_copy(index) || staged_at(index) != nullptr; }
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const;
    bool pinned(int64_t layer, int64_t expert) const;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const;
    bool pcie_layer(int64_t layer) const;
    uint64_t places_generation() const { return places_gen_; }
    /// The re-rank's move (choose_rerank_moves): whether `in` (not in the copy) can take `out`'s place (in it).
    bool can_take(int64_t layer, int64_t in, int64_t out) const;
    /// `bytes` (in's blob) are copied into out's place, which is in's from now on; out leaves RAM.  Returns the bytes
    /// copied (0, nothing changed, when the place has no host address).
    uint64_t take_place(int64_t layer, int64_t in, int64_t out, const uint8_t* bytes);

private:
    const ExpertFileMap& map_;
    static constexpr uint64_t kNoComplement = detail::kNoCacheComplement;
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
};

}  // namespace basalt::core
