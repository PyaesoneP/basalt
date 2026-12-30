// include/basalt/core/file_expert_source.hpp - the experts read from the model files: the source the engine runs on.
//
// FileExpertSource is the facade over the tier's components, and answers the ExpertSource interface from them:
//   - ExpertFileMap (expert_file_map.hpp): where each expert's bytes lie in the files, and the geometry;
//   - ResidentCopy (resident_copy.hpp): the RAM copy of the experts the GPUs do not hold, and its moves (ram());
//   - AppCache and StagePool (expert_slots.hpp): the slots the experts read from the files land in;
//   - RoleReaders and AheadReaders (expert_readers.hpp): the threads that read them.
// Calls go one way: the facade calls the components, the components call the platform; ResidentCopy reads the file
// map's geometry.  The decode thread, the read-ahead worker and the reader pools meet only through the cache's mutex
// and the readers' queues (see each component's header).
#pragma once

#include "basalt/core/expert_file_map.hpp"
#include "basalt/core/expert_readers.hpp"
#include "basalt/core/expert_slots.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/resident_copy.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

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
    /// The blob's bytes in the mapped pack (in place, read as touched), or null when it has none.
    const uint8_t* mapped_blob(int64_t layer, int64_t expert) const { return map_.mapped_blob(layer, expert); }
    const uint8_t* warm_blob(int64_t layer, int64_t expert) override;
    /// Whether what warm_blob gave is the expert's still: a cache slot may have gone to another since.
    bool still_warm(int64_t layer, int64_t expert, const uint8_t* at);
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
