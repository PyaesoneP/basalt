// src/core/expert_slots.cpp - the RAM slots the experts read from the files land in (see the header).
#include "basalt/core/expert_slots.hpp"
#include "basalt/core/expert_tier_plans.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>

namespace basalt::core {

// ================================ THE STAGING POOL ================================

StageSlot* StagePool::claim(int64_t layer, int64_t key, bool& fill) {
    fill = false;
    if (layer != layer_) {
        layer_ = layer;
        ++gen_;
    }
    const auto held = of_.find(key);
    if (held != of_.end() && slots_[held->second].key == key) {   // still staged: the same bytes, no read
        slots_[held->second].gen = gen_;
        return &slots_[held->second];
    }
    // the slot to fill: the one asked for longest ago among those no blob is needed from any more, else a new one
    const size_t pick = stage_victim(slots_, gen_);
    if (pick == slots_.size()) {
        StageSlot fresh;
        fresh.data = (uint8_t*) basalt::platform::alloc_aligned((size_t) bytes_, 4096);
        if (fresh.data == nullptr) return nullptr;
        std::memset(fresh.data, 0, (size_t) bytes_);   // the padding after the roles reads as zeros
        slots_.push_back(fresh);
    }
    StageSlot& s = slots_[pick];
    if (s.key >= 0) {
        const auto old = of_.find(s.key);
        if (old != of_.end() && old->second == pick) of_.erase(old);
    }
    s.key = key;
    s.gen = gen_;
    of_[key] = pick;
    fill = true;
    return &s;
}

void StagePool::forget(StageSlot* s) {
    of_.erase(s->key);
    s->key = -1;
}

void StagePool::close() {
    for (StageSlot& s : slots_)
        if (s.data != nullptr) basalt::platform::free_aligned(s.data);
    slots_.clear();
    of_.clear();
    layer_ = -1;
    gen_ = 0;
}

// ================================ THE APPLICATION CACHE ================================

// The application cache: one arena of blob slots, and no OS file cache: the files' cached pages are dropped here and
// every read of the slots is unbuffered.  A slot is the size of its layer's blob (rounded to a page), so a pack whose
// layers have blobs of several sizes keeps a region per size, each with its own LRU, and no slot is padded to the
// largest blob; every layer gets the same number of slots.
void AppCache::init(const ExpertFileMap& map, uint64_t stage_bytes) {
    const uint64_t want = want_;
    if (want == 0 || stage_bytes == 0) return;
    if (map.unbuffered_refused()) {
        basalt::log::warn("basalt", "--direct-cache-gib: the file system refuses unbuffered reads; cache off");
        return;
    }
    std::vector<uint64_t> cls_bytes, cls_slots;
    uint64_t k = 0;
    if (!detail::make_direct_cache_plan(map.layer_blob_bytes(), want, class_, cls_bytes, cls_slots, k)) return;
    uint64_t n = 0, total = 0;
    for (size_t c = 0; c < cls_bytes.size(); ++c) {
        n += cls_slots[c];
        total += cls_slots[c] * cls_bytes[c];
    }
    if (n < 16) { class_.clear(); return; }
    uint8_t* arena = (uint8_t*) basalt::platform::alloc_aligned((size_t) total, 2u << 20);
    if (arena == nullptr) {
        class_.clear();
        basalt::log::warn("basalt", "--direct-cache-gib: %.1f GiB of RAM is not available; cache off", (double) want / 1073741824.0);
        return;
    }
    std::memset(arena, 0, (size_t) total);   // commits the pages now; the padding after the roles reads as zeros
    // The lendable segment: the same classes in the same proportion; its slots follow the arena's.  It is page-locked
    // at its first lend (so a prompt's copies stream to and from it), as the rows' own RAM was at the first long prompt:
    // the VRAM the driver keeps for that is not there when the GPU's expert cache is sized, the same as before.
    std::vector<uint64_t> seg_slots(cls_bytes.size(), 0);
    if (lend_want_ > 0) {
        std::vector<int> seg_class;
        std::vector<uint64_t> seg_bytes, seg_n;
        uint64_t seg_k = 0;
        uint8_t* seg = nullptr;
        if (detail::make_direct_cache_plan(map.layer_blob_bytes(), lend_want_, seg_class, seg_bytes, seg_n, seg_k) &&
            seg_bytes == cls_bytes)
            seg = (uint8_t*) basalt::platform::alloc_aligned((size_t) lend_want_, 2u << 20);
        if (seg != nullptr) std::memset(seg, 0, (size_t) lend_want_);
        if (seg == nullptr) {
            basalt::log::warn("basalt", "application expert cache: the %.2f GiB lendable segment is not available; the "
                              "prompt rows get their own RAM", (double) lend_want_ / 1073741824.0);
        } else {
            lend_arena_ = seg;
            lend_bytes_ = lend_want_;
            seg_slots = seg_n;
        }
    }
    uint64_t seg_total = 0;
    for (const uint64_t x : seg_slots) seg_total += x;
    arena_ = arena;
    lend_first_ = (size_t) n;
    slots_.assign((size_t) (n + seg_total), StageSlot{});
    ahead_left_.reset(new std::atomic<int>[(size_t) (n + seg_total)]);
    for (uint64_t j = 0; j < n + seg_total; ++j) ahead_left_[j].store(0, std::memory_order_relaxed);
    lru_head_.assign(cls_bytes.size(), -1);
    lru_tail_.assign(cls_bytes.size(), -1);
    std::string sizes;
    uint8_t* at = arena;
    size_t i = 0;
    for (size_t c = 0; c < cls_bytes.size(); ++c) {
        for (uint64_t j = 0; j < cls_slots[c]; ++j, ++i) {
            slots_[i].data = at;
            slots_[i].cls = (int) c;
            at += cls_bytes[c];
            lru_push_front((int) i);
        }
        char b[64];
        std::snprintf(b, sizeof b, "%s%llu of %.2f MiB", c == 0 ? "" : ", ", (unsigned long long) (cls_slots[c] + seg_slots[c]),
                      (double) cls_bytes[c] / 1048576.0);
        sizes += b;
    }
    at = lend_arena_;
    for (size_t c = 0; c < cls_bytes.size(); ++c)
        for (uint64_t j = 0; j < seg_slots[c]; ++j, ++i) {
            slots_[i].data = at;
            slots_[i].cls = (int) c;
            at += cls_bytes[c];
            lru_push_front((int) i);
        }
    of_.reserve((size_t) (n + seg_total) * 2);
    map.drop_file_cache();
    uint64_t seg_used = 0;
    for (size_t c = 0; c < cls_bytes.size(); ++c) seg_used += seg_slots[c] * cls_bytes[c];
    basalt::log::info("basalt generate", "application expert cache: %llu slots (%s; %llu per layer), %.2f GiB, unbuffered reads%s",
                      (unsigned long long) (n + seg_total), sizes.c_str(), (unsigned long long) (k + (seg_total ? seg_total * k / n : 0)),
                      (double) (total + seg_used) / 1073741824.0,
                      lend_arena_ != nullptr ? (", " + std::to_string((unsigned long long) seg_total) +
                                                " of them in RAM a long prompt borrows for its rows").c_str() : "");
}

void AppCache::stop_ahead() {
    ahead_.reset();   // its reads land in the cache's slots
    ahead_left_.reset();
}

void AppCache::close() {
    stop_ahead();
    if (arena_ != nullptr) basalt::platform::free_aligned(arena_);
    arena_ = nullptr;
    if (lend_arena_ != nullptr) {
        if (lend_pinned_) (void) cudaHostUnregister(lend_arena_);
        basalt::platform::free_aligned(lend_arena_);
    }
    lend_arena_ = nullptr;
    lend_bytes_ = 0;
    lend_first_ = 0;
    lent_ = false;
    lend_pinned_ = false;
    slots_.clear();
    of_.clear();
    lru_head_.clear();
    lru_tail_.clear();
    class_.clear();
    layer_ = -1;
    gen_ = 0;
}

StageSlot* AppCache::claim(int64_t layer, int64_t key, bool& fill, bool count) {
    fill = false;
    if (count && layer != layer_) {
        layer_ = layer;
        ++gen_;
    }
    const auto held = of_.find(key);
    if (held != of_.end() && slots_[held->second].key == key) {
        StageSlot& h = slots_[held->second];
        h.gen = gen_;
        if (count) ++stats.hits;
        lru_unlink((int) held->second);
        lru_push_front((int) held->second);
        return &h;
    }
    int pick = lru_tail_[(size_t) class_[(size_t) layer]];
    while (pick >= 0 && ((slots_[(size_t) pick].key >= 0 && slots_[(size_t) pick].gen + kStageAge > gen_) ||
                         ahead_left_[(size_t) pick].load(std::memory_order_acquire) != 0))
        pick = slots_[(size_t) pick].prev;   // a fresh slot (no key) is free at any generation; a slot being read is not
    if (pick < 0) return nullptr;
    StageSlot& v = slots_[(size_t) pick];
    if (v.ahead) ++stats.ahead_unused;   // read ahead and never asked for
    v.ahead = false;
    if (v.key >= 0) {
        const auto old = of_.find(v.key);
        if (old != of_.end() && old->second == (size_t) pick) of_.erase(old);
    }
    v.key = key;
    v.gen = gen_;
    of_[key] = (size_t) pick;
    lru_unlink(pick);
    lru_push_front(pick);
    if (count) ++stats.misses;
    fill = true;
    return &v;
}

int AppCache::find(int64_t key) const {
    const auto h = of_.find(key);
    if (h == of_.end() || slots_[h->second].key != key) return -1;
    return (int) h->second;
}

void AppCache::forget(StageSlot* s) {
    of_.erase(s->key);
    s->key = -1;
}

void AppCache::drop_to_oldest(int sl) {
    StageSlot& v = slots_[(size_t) sl];
    if (v.key >= 0) {
        const auto old = of_.find(v.key);
        if (old != of_.end() && old->second == (size_t) sl) of_.erase(old);
    }
    v.key = -1;
    v.ahead = false;
    lru_unlink(sl);
    lru_push_back(sl);
}

AheadReaders& AppCache::ahead_start(const std::atomic<int>* busy) {
    if (!ahead_)
        ahead_.reset(new AheadReaders(kAheadReaders, ahead_left_.get(), slots_.size(), busy, kAheadBesideNeeded,
                                      kAheadReaders));
    return *ahead_;
}

void AppCache::ahead_issue(int sl, int chunks) {
    ahead_left_[(size_t) sl].store(chunks, std::memory_order_release);
    slots_[(size_t) sl].ahead = true;
    ++stats.ahead_issued;
}

void AppCache::ahead_cancel(int64_t layer, const int32_t* experts, int n, int64_t n_expert) {
    std::vector<int> freed;
    ahead_->cancel([&](int sl) { return ahead_stale(slots_[(size_t) sl].key, n_expert, layer, experts, n); }, freed);
    for (const int sl : freed) {
        drop_to_oldest(sl);   // the oldest place: the next claim of its size takes it
        ++stats.ahead_cancelled;
    }
}

bool AppCache::lend_ready(uint64_t bytes) {
    if (lend_arena_ == nullptr || lent_ || bytes > lend_bytes_) return false;
    if (!lend_pinned_) {
        if (cudaHostRegister(lend_arena_, (size_t) lend_bytes_, cudaHostRegisterPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt", "application expert cache: its %.2f GiB segment could not be page-locked; the "
                              "prompt rows get their own RAM", (double) lend_bytes_ / 1073741824.0);
            return false;
        }
        lend_pinned_ = true;
    }
    return true;
}

void* AppCache::lend(uint64_t bytes) {
    std::lock_guard<std::recursive_mutex> dl(mu_);
    // only the segment's slots that overlap the bytes lent are emptied; the others keep their blobs and stay in use
    const uint8_t* lent_end = lend_arena_ + bytes;
    lent_slots_.clear();
    for (size_t i = lend_first_; i < slots_.size(); ++i)
        if (slots_[i].data < lent_end) lent_slots_.push_back((int) i);
    const auto lent_slot = [&](int sl) {
        return (size_t) sl >= lend_first_ && slots_[(size_t) sl].data < lent_end;
    };
    if (ahead_) {
        std::vector<int> freed;
        ahead_->cancel(lent_slot, freed);
        for (const int i : lent_slots_) ahead_->wait(i);   // a chunk already started
    }
    for (const int i : lent_slots_) {
        StageSlot& v = slots_[(size_t) i];
        if (v.key >= 0) {
            const auto old = of_.find(v.key);
            if (old != of_.end() && old->second == (size_t) i) of_.erase(old);
        }
        v.key = -1;
        v.ahead = false;
        lru_unlink(i);
    }
    lent_ = true;
    return lend_arena_;
}

void AppCache::return_lent() {
    std::lock_guard<std::recursive_mutex> dl(mu_);
    if (!lent_) return;
    for (const int i : lent_slots_) lru_push_back(i);
    lent_slots_.clear();
    lent_ = false;
}

void AppCache::lru_push_back(int i) {
    StageSlot& s = slots_[(size_t) i];
    int& tail = lru_tail_[(size_t) s.cls];
    s.next = -1;
    s.prev = tail;
    if (tail >= 0) slots_[(size_t) tail].next = i;
    tail = i;
    if (lru_head_[(size_t) s.cls] < 0) lru_head_[(size_t) s.cls] = i;
}

void AppCache::lru_unlink(int i) {
    StageSlot& s = slots_[(size_t) i];
    if (s.prev >= 0) slots_[(size_t) s.prev].next = s.next; else lru_head_[(size_t) s.cls] = s.next;
    if (s.next >= 0) slots_[(size_t) s.next].prev = s.prev; else lru_tail_[(size_t) s.cls] = s.prev;
    s.prev = s.next = -1;
}

void AppCache::lru_push_front(int i) {
    StageSlot& s = slots_[(size_t) i];
    int& head = lru_head_[(size_t) s.cls];
    s.prev = -1;
    s.next = head;
    if (head >= 0) slots_[(size_t) head].prev = i;
    head = i;
    if (lru_tail_[(size_t) s.cls] < 0) lru_tail_[(size_t) s.cls] = i;
}

}  // namespace basalt::core
