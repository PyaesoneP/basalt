// include/basalt/core/expert_file_map.hpp - where every expert's bytes lie in the model files.
//
// Either the pack's mapped experts section (one blob after another, layer by layer) or, for an EXL3 pack that keeps
// its experts in the checkpoint's safetensors files, a mapping of each of those files (a blob is then its three
// roles' ranges, one after another, and no file holds a contiguous blob).  It owns the experts' geometry: the layer
// count, the experts per layer, and each layer's blob offset and size.
//
// Timelines: written only by open() and close(), on the thread that owns the source; every other member is const
// and is read from any thread (the decode thread, the reader pools, the read-ahead worker) between them.  A
// descriptor's demotion to buffered reads goes through its shared atomic (FilePiece::direct_live).
#pragma once

#include "basalt/core/file_piece.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

class ExpertFileMap {
public:
    ExpertFileMap() = default;
    ~ExpertFileMap() { close(); }
    ExpertFileMap(const ExpertFileMap&) = delete;
    ExpertFileMap& operator=(const ExpertFileMap&) = delete;

    /// Maps the model's `experts` section and checks its size against the loaded expert layout, or (an EXL3 pack with
    /// no experts section) maps the safetensors files the layout's index names.  `plain_direct`: a mapped pack's blobs
    /// are also read unbuffered (the application cache), through a descriptor opened here.  Refuses with the numbers.
    bool open(const FileRange& experts, int64_t n_layers, int64_t n_expert, bool plain_direct, std::string& err);
    void close();

    /// Whether any expert is readable (a mapped section or the in-place files).
    bool readable() const { return base_ != nullptr || !ext_maps_.empty(); }
    /// The EXL3 in-place mode: the experts stay in the checkpoint's files (base() is null then).
    bool in_place() const { return !ext_maps_.empty(); }
    size_t in_place_files() const { return ext_maps_.size(); }

    int64_t n_layers() const { return n_layers_; }
    int64_t n_expert() const { return n_expert_; }
    int64_t blobs() const { return blobs_; }
    const std::vector<uint64_t>& layer_offsets() const { return layer_offsets_; }
    const std::vector<uint64_t>& layer_blob_bytes() const { return layer_blob_bytes_; }
    /// The largest blob of any layer.
    uint64_t largest_blob() const;
    /// Every expert's bytes (n_layers x n_expert blobs).
    uint64_t expert_bytes() const;

    /// The mapped experts section: its first byte, its size, and where it starts in the file.
    const uint8_t* base() const { return base_; }
    uint64_t mapped_bytes() const { return mapped_bytes_; }
    uint64_t file_off() const { return file_off_; }
    /// A plain descriptor of the mapped file (-1 when it did not open), and its path.
    int fd() const { return fd_; }
    const std::string& path() const { return path_; }
    /// The unbuffered descriptor of a mapped pack opened for the application cache, or -1.
    int plain_direct() const { return plain_direct_; }

    /// Whether the file system refused an unbuffered descriptor of any expert file (the application cache is off then).
    bool unbuffered_refused() const;
    /// Asks the OS to drop the expert files' cached pages (the application cache and the RAM copy read around it).
    void drop_file_cache() const;
    /// Drops the mapping's resident pages, then the files' cached pages.
    void drop_mapped_pages() const;

    /// The blob's bytes in the mapped section, or nullptr (an index out of range, or the in-place mode).
    const uint8_t* mapped_blob(int64_t layer, int64_t expert) const;
    /// The host address of role `r` (0 gate, 1 up, 2 down) of `(layer, expert)` and its bytes, or nullptr.
    const uint8_t* ext_role(int64_t layer, int64_t expert, int r, uint64_t& bytes) const;
    /// The EXL3 blob's three roles as file ranges, in blob order (3 of them), or 0 for an index out of range.  The roles
    /// lie one after another in the blob; the bytes after them are its padding (under 256 B).  A contiguous blob of a
    /// mapped pack gives three too once the application cache is on (its thirds, one after another in the file), so
    /// the cache reads it as it reads an EXL3 one; else 0.
    int pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const;
    /// The blob's bytes from the mapped file into `dst`.
    bool copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const;

private:
    // ---- EXL3 packs (expert layout v8): the experts stay in the checkpoint's safetensors files, read in place.
    // Maps every file the layout's index names; a blob is then its three roles' ranges, one after another, and
    // there is no contiguous blob in any file (mapped_blob stays null).  Linux only, like the packs.
    bool open_extents(std::string& err);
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
    platform::MappedFile view_;               ///< the mapped experts; base_ is its first byte
    const uint8_t* base_ = nullptr;
    uint64_t file_off_ = 0;                   ///< where the experts start in the mapped file
    int64_t blobs_ = 0;
    int64_t n_layers_ = 0;
    int64_t n_expert_ = 0;
    uint64_t mapped_bytes_ = 0;
    std::vector<uint64_t> layer_offsets_, layer_blob_bytes_;
    int fd_ = -1;
    std::string path_;   ///< the mapped file, which the bulk reads open unbuffered
    /// A mapped pack with the application cache: an unbuffered descriptor of `path_` (-1 otherwise), and its state as
    /// the readers see it (ExtMap::direct_live).
    int plain_direct_ = -1;
    std::shared_ptr<std::atomic<int>> plain_direct_live_;
};

}  // namespace basalt::core
