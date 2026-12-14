// src/core/expert_file_map.cpp - where every expert's bytes lie in the model files (see the header).
#include "basalt/core/expert_file_map.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace basalt::core {

bool ExpertFileMap::open(const FileRange& experts, int64_t n_layers, int64_t n_expert, bool plain_direct,
                         std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = basalt::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
        layout.fmt.size() != (size_t) n_layers) {
        err = "FileExpertSource: the native expert layout is incomplete";
        return false;
    }
    uint64_t at = 0;
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const size_t i = (size_t) layer;
        const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
        if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
            bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
            err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
            return false;
        }
        const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
        if (at > want || layer_bytes > want - at) {
            err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                  std::to_string(layer);
            return false;
        }
        layer_offsets[i] = layout.offset[i];
        layer_blob_bytes[i] = bytes;
        at += layer_bytes;
    }
    if (at != want) {
        err = "FileExpertSource: the native expert layout has an inconsistent size";
        return false;
    }
    // An EXL3 pack that keeps its experts in the checkpoint's safetensors files has no experts section to map (a
    // pack that copied them into one still maps it as ever, and reads nothing of the safetensors).
    if (layout.extents() && !experts.exists()) {
        blobs_ = (int64_t) blob_count;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_offsets_ = std::move(layer_offsets);
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        if (!open_extents(err)) { close(); return false; }
        return true;
    }
    const std::string& path = experts.path;
    uint64_t fsize = 0;
    if (!platform::file_size(path, fsize)) { err = "FileExpertSource: cannot open " + path; return false; }
    // a whole file is exactly the experts; a section must be, and lie inside the file
    const uint64_t have = experts.bytes != 0 ? experts.bytes : fsize;
    if (have != want || experts.offset > fsize || have > fsize - experts.offset) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) have,
                      (unsigned long long) want);
        err = buf;
        return false;
    }
    platform::MapOptions mo;
    mo.offset = experts.offset;
    mo.bytes = want;
    mo.shared = true;
    std::string map_err;
    auto view_map = platform::MappedFile::open_ro(path, &map_err, mo);
    if (!view_map) { err = "FileExpertSource: " + map_err; return false; }
    // A plain descriptor for the prompt path's positional reads: the view stays read-only for the compute.  The
    // bulk fills read it unbuffered through the loader.  A failure here is not fatal - the caller
    // falls back to copying from the view.
    fd_ = platform::open_fd_utf8(path);
    path_ = path;
    view_ = std::move(*view_map);
    file_off_ = experts.offset;
    base_ = view_.data();
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    if (plain_direct && fd_ >= 0) {   // the application cache: the blobs it reads come unbuffered from the pack
        plain_direct_ = platform::open_unbuffered(path);
        uint64_t dev = 0, ino = 0, ddev = 0, dino = 0;
        if (plain_direct_ >= 0 && (!platform::file_identity(fd_, dev, ino) ||
                                   !platform::file_identity(plain_direct_, ddev, dino) || dev != ddev || ino != dino)) {
            platform::close_fd(plain_direct_);   // not the open file (replaced between the opens): no cache
            plain_direct_ = -1;
        }
        plain_direct_live_ = std::make_shared<std::atomic<int>>(plain_direct_);
    }
    return true;
}

void ExpertFileMap::close() {
    view_.reset();
    platform::close_fd(fd_);
    fd_ = -1;
    if (plain_direct_ >= 0) platform::close_fd(plain_direct_);
    plain_direct_ = -1;
    plain_direct_live_.reset();
    path_.clear();
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    file_off_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    for (ExtMap& m : ext_maps_) {
        platform::close_fd(m.fd);
        if (m.direct >= 0) platform::close_fd(m.direct);
    }
    ext_maps_.clear();   // the views unmap with them
}

bool ExpertFileMap::open_extents(std::string& err) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (!lay.extents() || lay.role_n.size() != (size_t) (3 * n_layers_) ||
        lay.ext_off.size() != (size_t) ((int64_t) n_layers_ * n_expert_)) {
        err = "FileExpertSource: the EXL3 expert index does not match the layout";
        return false;
    }
    for (const std::string& path : lay.ext_paths) {
        std::string merr;
        platform::MapOptions mo;
        mo.shared = true;
        auto view = platform::MappedFile::open_ro(path, &merr, mo);
        if (!view) { err = "FileExpertSource: " + merr; return false; }
        ExtMap m;
        m.bytes = view->size();
        m.base = view->data();
        m.view = std::move(*view);
        m.fd = platform::open_fd_utf8(path);
        if (m.fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
        m.direct = platform::open_unbuffered(path);   // -1 where the file system refuses it: the span reads buffered
        m.direct_live = std::make_shared<std::atomic<int>>(m.direct);
        if (m.direct >= 0) {
            // The mapping, the buffered descriptor and the unbuffered one are three opens of one path. A file
            // replaced between them leaves the readers on different bytes; the checks below are the only thing
            // that notices, and the unbuffered one is the one that can be dropped without losing the run.
            uint64_t dev = 0, ino = 0, ddev = 0, dino = 0;
            if (!platform::file_identity(m.fd, dev, ino) || !platform::file_identity(m.direct, ddev, dino) ||
                dev != ddev || ino != dino) {
                platform::close_fd(m.direct);
                m.direct = -1;
                m.direct_live->store(-1);
                basalt::log::warn("basalt", "FileExpertSource: the unbuffered descriptor of %s is not the open file; its reads stay buffered",
                                  path.c_str());
            }
        }
        ext_maps_.push_back(std::move(m));
    }
    for (int64_t l = 0; l < n_layers_; ++l) {
        uint64_t sum = 0;
        for (int r = 0; r < 3; ++r) sum += lay.role_n[(size_t) (3 * l + r)];
        if (sum > layer_blob_bytes_[(size_t) l] || layer_blob_bytes_[(size_t) l] - sum >= 256) {   // (+ the pad)
            err = "FileExpertSource: EXL3 roles do not make the blob of layer " + std::to_string(l);
            return false;
        }
        for (int64_t e = 0; e < n_expert_; ++e)
            for (int r = 0; r < 3; ++r) {
                uint64_t bytes = 0;
                if (ext_role(l, e, r, bytes) == nullptr) {
                    err = "FileExpertSource: expert " + std::to_string(e) + " of layer " + std::to_string(l) +
                          " runs past the end of " + lay.ext_paths[(size_t) lay.ext_file[(size_t) (l * n_expert_ + e)]];
                    return false;
                }
            }
    }
    basalt::log::info("basalt generate", "EXL3 experts read in place from %zu safetensors files (experts.idx)",
                      lay.ext_paths.size());
    return true;
}

uint64_t ExpertFileMap::largest_blob() const {
    uint64_t m = 0;
    for (const uint64_t b : layer_blob_bytes_) m = std::max(m, b);
    return m;
}

uint64_t ExpertFileMap::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

const uint8_t* ExpertFileMap::ext_role(int64_t layer, int64_t expert, int r, uint64_t& bytes) const {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const size_t k = (size_t) (layer * n_expert_ + expert);
    const size_t i = (size_t) (3 * layer + r);
    if (i >= lay.role_n.size() || k >= lay.ext_off.size() || ext_maps_.empty() ||
        (size_t) lay.ext_file[k] >= ext_maps_.size())   // the index's shard ids are its own ext_paths' positions
        return nullptr;
    const ExtMap& m = ext_maps_[(size_t) lay.ext_file[k]];
    const uint64_t off = lay.ext_off[k] + lay.role_at[i];
    bytes = lay.role_n[i];
    if (off > m.bytes || bytes > m.bytes - off) return nullptr;
    return m.base + (size_t) off;
}

int ExpertFileMap::pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const {
    if (layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (ext_maps_.empty()) {   // a mapped pack's blob, one range of the file: three pieces one after another
        const uint8_t* b = plain_direct_ >= 0 ? mapped_blob(layer, expert) : nullptr;
        if (b == nullptr) return 0;
        const uint64_t bytes = layer_blob_bytes_[(size_t) layer], off = file_off_ + (uint64_t) (b - base_);
        const uint64_t cut[4] = {0, bytes / 3, 2 * (bytes / 3), bytes};
        if (cut[1] == 0) return 0;
        const int direct = plain_direct_live_ != nullptr ? plain_direct_live_->load(std::memory_order_relaxed) : plain_direct_;
        for (int r = 0; r < 3; ++r)
            out[r] = FilePiece{fd_, off + cut[r], cut[r + 1] - cut[r], cut[r], b + (size_t) cut[r], direct,
                               plain_direct_live_.get()};
        return 3;
    }
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const size_t k = (size_t) (layer * n_expert_ + expert);
    if (k >= lay.ext_off.size() || (size_t) lay.ext_file[k] >= ext_maps_.size()) return 0;
    const ExtMap& m = ext_maps_[(size_t) lay.ext_file[k]];
    uint64_t at = 0;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        if (i >= lay.role_n.size()) return 0;
        const uint64_t off = lay.ext_off[k] + lay.role_at[i], bytes = lay.role_n[i];
        if (off > m.bytes || bytes > m.bytes - off) return 0;
        out[r] = FilePiece{m.fd, off, bytes, at, m.base + (size_t) off,
                           m.direct_live != nullptr ? m.direct_live->load(std::memory_order_relaxed) : m.direct,
                           m.direct_live.get()};
        at += bytes;
    }
    return 3;
}

bool ExpertFileMap::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
    if (dst == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    if (ext_maps_.empty()) {
        const uint8_t* b = mapped_blob(layer, expert);
        if (b == nullptr) return false;
        std::memcpy(dst, b, (size_t) layer_blob_bytes_[(size_t) layer]);
        return true;
    }
    FilePiece p[3];
    if (pieces(layer, expert, p) != 3) return false;
    for (const FilePiece& x : p) std::memcpy(dst + x.dst, x.mapped, (size_t) x.bytes);
    return true;
}

const uint8_t* ExpertFileMap::mapped_blob(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t i = (size_t) layer;
    if (i >= layer_offsets_.size() || i >= layer_blob_bytes_.size()) return nullptr;
    const uint64_t blob_bytes = layer_blob_bytes_[i];
    if (blob_bytes == 0 || (uint64_t) expert > std::numeric_limits<uint64_t>::max() / blob_bytes) return nullptr;
    const uint64_t expert_offset = (uint64_t) expert * blob_bytes;
    const uint64_t layer_offset = layer_offsets_[i];
    if (layer_offset > mapped_bytes_ || expert_offset > mapped_bytes_ - layer_offset) return nullptr;
    const uint64_t offset = layer_offset + expert_offset;
    if (blob_bytes > mapped_bytes_ - offset) return nullptr;
    return base_ + (size_t) offset;
}

bool ExpertFileMap::unbuffered_refused() const {
    bool refused = ext_maps_.empty() && plain_direct_ < 0;
    for (const ExtMap& m : ext_maps_) refused = refused || m.direct < 0;
    return refused;
}

void ExpertFileMap::drop_file_cache() const {
    if (base_ != nullptr) basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    for (const ExtMap& m : ext_maps_) basalt::platform::advise_dontneed(m.fd, 0, m.bytes);
}

void ExpertFileMap::drop_mapped_pages() const {
    if (base_ != nullptr) {
        (void) basalt::platform::drop_mapped_view(base_, mapped_bytes_, 0, mapped_bytes_);
        basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    }
    for (const ExtMap& m : ext_maps_) {
        (void) basalt::platform::drop_mapped_view(m.base, m.bytes, 0, m.bytes);
        basalt::platform::advise_dontneed(m.fd, 0, m.bytes);
    }
}

}  // namespace basalt::core
