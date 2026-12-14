// src/core/resident_moves.cpp - the RAM copy's moves (see resident_copy.hpp): the adaptive tier's exchanges and free
// places, the re-rank's place takes, and the homes of the experts a shrinking VRAM cache gives up.
#include "basalt/core/resident_copy.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

bool ResidentCopy::can_take(int64_t layer, int64_t in, int64_t out) const {
    const size_t io = (size_t) (layer * map_.n_expert() + out), ii = (size_t) (layer * map_.n_expert() + in);
    return io < complement_offsets_.size() && complement_offsets_[io] != kNoComplement &&
           complement_offsets_[ii] == kNoComplement;
}

uint64_t ResidentCopy::take_place(int64_t layer, int64_t in, int64_t out, const uint8_t* bytes_in) {
    const size_t io = (size_t) (layer * map_.n_expert() + out), ii = (size_t) (layer * map_.n_expert() + in);
    const uint64_t off = complement_offsets_[io], bytes = map_.layer_blob_bytes()[(size_t) layer];
    uint8_t* dst = (uint8_t*) host_at(off, bytes);
    if (dst == nullptr) return 0;
    std::memcpy(dst, bytes_in, (size_t) bytes);
    complement_offsets_[ii] = off;
    complement_offsets_[io] = kNoComplement;
    ++places_gen_;
    return bytes;
}

// Main thread only, between requests, after wait_commit / apply_pending / xq_drain: no pool, keep-alive or read-ahead
// thread reads blob() or the offsets then.  Regions are appended in the offset space (homes_next_ only grows).
bool ResidentCopy::homes_take(const std::vector<std::pair<int32_t, int32_t>>& experts, std::string& err,
                                  std::vector<uint8_t*>& dst) {
    err.clear();
    dst.clear();
    if (!complement_ready_ || !homes_pending_.empty()) { err = "no resident copy to give homes to"; return false; }
    if (!staged_.empty()) { err = "an exchange is in flight"; return false; }
    uint64_t total = 0;
    for (const auto& [l, e] : experts) {
        if (l < 0 || e < 0 || l >= map_.n_layers() || e >= map_.n_expert()) { err = "an expert outside the model"; return false; }
        total += map_.layer_blob_bytes()[(size_t) l];
    }
    if (total == 0) return true;
    // the RAM left over keeps the homes reserve free above the reserve (what the guard stops a request at)
    const uint64_t budget = basalt::platform::ram_budget();
    if (total > budget || homes_reserve_ > budget - total) {
        const uint64_t room = budget > homes_reserve_ ? budget - homes_reserve_ : 0;
        err = "the experts the cache gives back need " + std::to_string((total + (1u << 20) - 1) >> 20) +
              " MiB of RAM, and " + std::to_string(room >> 20) + " MiB are free above the RAM floor";
        return false;
    }
    // regions of a bounded size: one that no expert uses any more can then be returned on its own
    constexpr uint64_t kRegionBytes = 96ull << 20;
    if (homes_next_ < homes_start()) homes_next_ = homes_start();
    size_t k = 0;
    while (k < experts.size()) {
        uint64_t bytes = 0;
        size_t n = 0;
        while (k + n < experts.size() && (n == 0 || bytes < kRegionBytes))
            bytes += map_.layer_blob_bytes()[(size_t) experts[k + n++].first];
        detail::HomeRegion r;
        r.bytes = bytes;
        if (complement_pinned_ || top_pinned_) {
            void* arena = nullptr;
            if (cudaHostAlloc(&arena, (size_t) bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                void* alias = nullptr;
                if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
                    r.arena = arena;
                    r.device = (const uint8_t*) alias;
                    r.pinned = true;
                } else {
                    (void) cudaFreeHost(arena);
                }
            }
            (void) cudaGetLastError();
        }
        if (r.arena == nullptr) {
            r.arena = std::malloc((size_t) bytes);
            if (r.arena == nullptr) {
                err = "the RAM for the experts the cache gives back could not be allocated";
                dst.clear();
                homes_abort();
                return false;
            }
            if (complement_locked_ > 0 || top_locked_ > 0)
                r.locked = basalt::platform::lock_resident(r.arena, bytes).locked_bytes;
        }
        r.base = homes_next_;
        homes_next_ += bytes;
        homes_.push_back(r);
        uint64_t at = 0;
        for (size_t m = 0; m < n; ++m) {
            const auto& [l, e] = experts[k + m];
            homes_pending_.emplace_back((size_t) l * (size_t) map_.n_expert() + (size_t) e, r.base + at);
            dst.push_back((uint8_t*) r.arena + (size_t) at);
            at += map_.layer_blob_bytes()[(size_t) l];
        }
        k += n;
    }
    return true;
}

void ResidentCopy::homes_commit() {
    for (const auto& [i, off] : homes_pending_)
        if (i < complement_offsets_.size()) complement_offsets_[i] = off;
    homes_pending_.clear();
    ++places_gen_;
}

void ResidentCopy::homes_abort() {
    homes_pending_.clear();
    (void) homes_reclaim();
}

bool ResidentCopy::home_release(int64_t layer, int64_t expert) {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= map_.n_layers() || expert >= map_.n_expert()) return false;
    const size_t i = (size_t) layer * (size_t) map_.n_expert() + (size_t) expert;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start())
        return false;
    spare_free_.emplace_back(complement_offsets_[i], map_.layer_blob_bytes()[(size_t) layer]);
    complement_offsets_[i] = kNoComplement;
    ++places_gen_;
    return true;
}

uint64_t ResidentCopy::homes_reclaim() {
    uint64_t freed = 0;
    for (size_t k = homes_.size(); k-- > 0;) {
        const detail::HomeRegion r = homes_[k];
        if (detail::home_region_used(r, complement_offsets_)) continue;
        bool pending = false;
        for (const auto& p : homes_pending_) pending = pending || (p.second >= r.base && p.second - r.base < r.bytes);
        if (pending) continue;
        spare_free_.erase(std::remove_if(spare_free_.begin(), spare_free_.end(),
                                         [&](const std::pair<uint64_t, uint64_t>& f) {
                                             return f.first >= r.base && f.first - r.base < r.bytes;
                                         }),
                          spare_free_.end());
        if (r.pinned) (void) cudaFreeHost(r.arena);
        else {
            if (r.locked > 0) basalt::platform::unlock_resident(r.arena, r.locked);
            std::free(r.arena);
        }
        freed += r.bytes;
        homes_.erase(homes_.begin() + (ptrdiff_t) k);
    }
    return freed;
}

uint64_t ResidentCopy::homes_compact() {
    if (!complement_ready_ || homes_.empty() || !homes_pending_.empty() || !staged_.empty() || exchange_live()) return 0;
    std::vector<std::pair<int32_t, int32_t>> live;
    uint64_t used = 0;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) {
        if (complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start()) continue;
        const int32_t l = (int32_t) (i / (size_t) map_.n_expert());
        live.emplace_back(l, (int32_t) (i % (size_t) map_.n_expert()));
        used += map_.layer_blob_bytes()[(size_t) l];
    }
    constexpr uint64_t kSlackBytes = 96ull << 20;   // one region of slack is not worth a copy
    const uint64_t held = homes_bytes();
    if (held < used + kSlackBytes) return 0;
    if (live.empty()) return homes_reclaim();
    std::string err;
    std::vector<uint8_t*> dst;
    if (!homes_take(live, err, dst)) return 0;
    // the copies are made from the old places; the offsets move only at the commit
    for (size_t k = 0; k < live.size(); ++k) {
        const size_t i = (size_t) live[k].first * (size_t) map_.n_expert() + (size_t) live[k].second;
        const uint64_t bytes = map_.layer_blob_bytes()[(size_t) live[k].first];
        const uint8_t* from = host_at(complement_offsets_[i], bytes);
        if (from == nullptr) { homes_abort(); return 0; }
        std::memcpy(dst[k], from, (size_t) bytes);
    }
    homes_commit();
    (void) homes_reclaim();
    return held - homes_bytes();
}

bool ResidentCopy::exchange_live() const {
    return std::any_of(override_.begin(), override_.end(), [](const uint8_t* p) { return p != nullptr; });
}

uint64_t ResidentCopy::homes_bytes() const {
    uint64_t n = 0;
    for (const auto& r : homes_) n += r.bytes;
    return n;
}

bool ResidentCopy::reserve_exchanges(int64_t n, std::string& err) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    uint64_t blob = 0;
    for (const uint64_t b : map_.layer_blob_bytes()) blob = std::max(blob, b);
    if (blob == 0 || n <= 0) { err = "FileExpertSource: no expert geometry for the exchange buffers"; return false; }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
        xstage_ = nullptr;
        xstage_cap_ = 0;
    }
    const size_t total = (size_t) n * (size_t) blob;
    if (total > platform::ram_budget()) {
        err = "the exchange buffers need " + std::to_string(total >> 20) + " MiB of RAM, which is not available";
        return false;
    }
    void* p = nullptr;
    if (cudaHostAlloc(&p, total, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
        xstage_pinned_ = true;
    } else {
        (void) cudaGetLastError();
        p = std::malloc(total);
        xstage_pinned_ = false;
        if (p == nullptr) { err = "FileExpertSource: cannot allocate the exchange buffers"; return false; }
    }
    xstage_ = (uint8_t*) p;
    xstage_cap_ = n;
    xstage_blob_ = blob;
    return true;
}

uint8_t* ResidentCopy::spare_take(int64_t layer, uint64_t& off) {
    if (!complement_ready_ || layer < 0 || layer >= map_.n_layers()) return nullptr;
    const uint64_t need = map_.layer_blob_bytes()[(size_t) layer];
    size_t pick = spare_free_.size();
    for (size_t i = spare_free_.size(); i-- > 0;)   // a place outside the homes first: those regions can then be freed
        if (spare_free_[i].second == need && (pick == spare_free_.size() || spare_free_[i].first < homes_start())) {
            pick = i;
            if (spare_free_[i].first < homes_start()) break;
        }
    if (pick == spare_free_.size()) return nullptr;
    off = spare_free_[pick].first;
    spare_free_[pick] = spare_free_.back();
    spare_free_.pop_back();
    return (uint8_t*) host_at(off, need);
}

bool ResidentCopy::spare_land(int64_t layer, int64_t out, uint64_t off) {
    if (!complement_ready_ || layer < 0 || out < 0 || layer >= map_.n_layers() || out >= map_.n_expert()) return false;
    const size_t i = (size_t) layer * (size_t) map_.n_expert() + (size_t) out;
    if (i >= complement_offsets_.size() || complement_offsets_[i] != kNoComplement ||
        host_at(off, map_.layer_blob_bytes()[(size_t) layer]) == nullptr) return false;
    complement_offsets_[i] = off;
    ++exchanges_;
    ++places_gen_;
    return true;
}

bool ResidentCopy::spare_release(int64_t layer, int64_t in) {
    if (!complement_ready_ || layer < 0 || in < 0 || layer >= map_.n_layers() || in >= map_.n_expert()) return false;
    const size_t i = (size_t) layer * (size_t) map_.n_expert() + (size_t) in;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) return false;
    spare_free_.emplace_back(complement_offsets_[i], map_.layer_blob_bytes()[(size_t) layer]);
    complement_offsets_[i] = kNoComplement;
    ++places_gen_;
    return true;
}

void ResidentCopy::spare_return(int64_t layer, uint64_t off) {
    if (layer >= 0 && layer < map_.n_layers()) spare_free_.emplace_back(off, map_.layer_blob_bytes()[(size_t) layer]);
}

uint8_t* ResidentCopy::exchange_buffer(int64_t q) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool ResidentCopy::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    if (!has_resident(layer, in) || has_resident(layer, out) || exchange_buffer(q) == nullptr) return false;
    const size_t i_in = (size_t) layer * (size_t) map_.n_expert() + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) map_.n_expert() + (size_t) out;
    if (override_.empty()) override_.assign((size_t) map_.blobs(), nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.q == q) return false;
    override_[i_out] = exchange_buffer(q);
    staged_.push_back({i_in, i_out, q, map_.layer_blob_bytes()[(size_t) layer]});
    return true;
}

bool ResidentCopy::copy_exchanges(uint64_t max_bytes) {
    uint64_t base = 0;
    const uint64_t end = xcopy_at_ + max_bytes;
    for (const Exchange& x : staged_) {
        const uint64_t lo = std::max(base, xcopy_at_), hi = std::min(base + x.bytes, end);
        const uint8_t* src = override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        const uint8_t* dst = at != kNoComplement ? host_at(at, x.bytes) : nullptr;
        if (lo < hi && src != nullptr && dst != nullptr)
            std::memcpy((uint8_t*) dst + (size_t) (lo - base), src + (lo - base), (size_t) (hi - lo));
        base += x.bytes;
    }
    xcopy_at_ = std::min(end, base);
    xcopied_ = xcopy_at_ >= base;
    return xcopied_;
}

int64_t ResidentCopy::commit_exchanges() {
    int64_t n = 0;
    const bool copied = xcopied_;
    xcopied_ = false;
    if (!copied && xcopy_at_ > 0) copy_exchanges(~0ull >> 1);   // the rest of a partial copy (the same bytes)
    const bool done = xcopied_ || copied;
    xcopied_ = false;
    xcopy_at_ = 0;
    for (const Exchange& x : staged_) {
        const uint8_t* src = override_[x.out];
        const uint64_t at = complement_offsets_[x.in];
        const uint8_t* dst = at != kNoComplement ? host_at(at, x.bytes) : nullptr;
        if (src != nullptr && dst != nullptr) {
            if (!done) std::memcpy((uint8_t*) dst, src, (size_t) x.bytes);
            if (detail::exchange_cache_complement(complement_offsets_, x.in, x.out)) ++n;
        }
        override_[x.out] = nullptr;
    }
    if (!staged_.empty()) ++places_gen_;
    staged_.clear();
    exchanges_ += n;
    return n;
}

}  // namespace basalt::core
