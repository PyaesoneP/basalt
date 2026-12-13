// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <deque>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

namespace detail {

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t choose_resident_room(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                             int64_t lend_from, uint64_t spare_bytes, bool& spares_fit) {
    spares_fit = spare_bytes > 0 && base_bytes <= budget && spare_bytes <= budget - base_bytes;
    return choose_resident_keep_from(slot_bytes, base_bytes, spares_fit ? budget - spare_bytes : budget, lend_from);
}

uint64_t budget_lend_room(uint64_t budget_bytes, uint64_t complement_bytes) {
    return budget_bytes > 0 && budget_bytes >= complement_bytes ? budget_bytes : 0;
}

std::vector<RerankMove> choose_rerank_moves(const std::vector<float>& heat, int64_t n_layers, int64_t n_expert,
                                            const std::function<bool(int64_t, int64_t)>& resident,
                                            const std::function<bool(int64_t, int64_t)>& movable) {
    std::vector<std::pair<float, RerankMove>> gains;
    if (heat.size() != (size_t) (n_layers * n_expert)) return {};
    std::vector<std::pair<float, int32_t>> outside, inside;
    for (int64_t l = 0; l < n_layers; ++l) {
        outside.clear();
        inside.clear();
        for (int64_t e = 0; e < n_expert; ++e) {
            const float c = heat[(size_t) (l * n_expert + e)];
            if (resident(l, e)) inside.emplace_back(c, (int32_t) e);
            else if (c >= kRerankMinUses && movable(l, e)) outside.emplace_back(c, (int32_t) e);
        }
        std::sort(outside.begin(), outside.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::sort(inside.begin(), inside.end(), [](const auto& a, const auto& b) { return a.first < b.first || (a.first == b.first && a.second < b.second); });
        for (size_t j = 0; j < outside.size() && j < inside.size() && outside[j].first > kRerankMargin * inside[j].first; ++j)
            gains.push_back({outside[j].first - inside[j].first, {(int32_t) l, outside[j].second, inside[j].second}});
    }
    std::stable_sort(gains.begin(), gains.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<RerankMove> moves;
    moves.reserve(gains.size());
    for (const auto& g : gains) moves.push_back(g.second);
    return moves;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

int home_region_find(const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes) {
    for (size_t i = 0; i < regions.size(); ++i) {
        const HomeRegion& r = regions[i];
        if (off >= r.base && off - r.base <= r.bytes && bytes <= r.bytes - (off - r.base)) return (int) i;
    }
    return -1;
}

bool home_region_used(const HomeRegion& r, const std::vector<uint64_t>& offsets) {
    for (const uint64_t o : offsets)
        if (o != kNoCacheComplement && o >= r.base && o - r.base < r.bytes) return true;
    return false;
}

bool make_direct_cache_plan(const std::vector<uint64_t>& layer_blob_bytes, uint64_t budget, std::vector<int>& layer_class,
                            std::vector<uint64_t>& class_bytes, std::vector<uint64_t>& class_slots, uint64_t& per_layer) {
    layer_class.assign(layer_blob_bytes.size(), 0);
    class_bytes.clear();
    class_slots.clear();
    per_layer = 0;
    std::vector<uint64_t> class_layers;
    uint64_t one_each = 0;   // one slot for every layer
    bool empty_blob = layer_blob_bytes.empty();
    for (size_t l = 0; l < layer_blob_bytes.size() && !empty_blob; ++l) {
        const uint64_t b = (layer_blob_bytes[l] + 4095) & ~4095ull;
        if (b == 0) {
            empty_blob = true;
            break;
        }
        size_t c = 0;
        while (c < class_bytes.size() && class_bytes[c] != b) ++c;
        if (c == class_bytes.size()) {
            class_bytes.push_back(b);
            class_layers.push_back(0);
        }
        ++class_layers[c];
        layer_class[l] = (int) c;
        one_each += b;
    }
    if (empty_blob || budget / one_each == 0) {
        layer_class.clear();
        class_bytes.clear();
        return false;
    }
    per_layer = budget / one_each;
    for (const uint64_t n : class_layers) class_slots.push_back(per_layer * n);
    return true;
}

}  // namespace detail

namespace {

bool available_memory_bytes(uint64_t& bytes) {
    basalt::platform::HostMemory m;
    if (!basalt::platform::host_available_memory(m)) return false;
    bytes = m.available;
    return bytes > 0;
}

/// `p`'s unbuffered descriptor could not deliver the bytes it was asked for: the file reads buffered from now on.
/// One failure is enough, because retrying the same descriptor on every job is what turns a refused read into a
/// per-job mapping copy. The descriptor stays open (it is the map's file); only the readers stop choosing it.
void demote_direct(const FilePiece& p, const char* why) {
    if (p.direct < 0 || p.direct_live == nullptr) return;
    int expected = p.direct;
    if (p.direct_live->compare_exchange_strong(expected, -1))
        basalt::log::warn("basalt", "EXL3 direct read failed (%s): descriptor %d reads buffered from now on", why, p.direct);
}

}  // namespace

// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::FileExpertSource() = default;
// The threads that read one batch of staged roles, while the caller goes on: blob i's roles are read once wait(i)
// returns.  Each role is read through the buffered descriptor, so the file cache serves what it holds, as the
// mapping would.
struct FileExpertSource::RoleReaders {
    struct Task {
        FilePiece p;
        uint8_t* dst = nullptr;
        int blob = 0;
        // direct form (the application cache): one aligned chunk [ca, cb) of the expert's span, read unbuffered and
        // scattered into the blob's three roles
        bool chunk = false;
        uint64_t ca = 0, cb = 0;
        FilePiece pc[3];
    };
    struct ChunkBuf {
        uint8_t* data = nullptr;
        uint64_t cap = 0;
        ~ChunkBuf() { basalt::platform::free_aligned(data); }
    };
    static inline std::atomic<uint64_t> chunks_ok{0}, chunks_fallback{0};
    // Where a fill's latency goes (the application-cache log line): all fields under `mu`.
    using Clock = std::chrono::steady_clock;
    Clock::time_point t0;                 ///< the batch was started
    uint64_t st_fill_us = 0, st_fills = 0, st_fill_max_us = 0;   ///< issue -> every task of the blob read
    uint64_t st_claim_us = 0, st_read_us = 0, st_tasks = 0;      ///< per task: queued, then read
    uint64_t seen_fill_us = 0, seen_fills = 0, seen_claim_us = 0, seen_read_us = 0, seen_tasks = 0;
    static uint64_t us_of(Clock::duration d) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(d).count();
    }
    /// The averages since the last call (ms): a fill from the batch's start to its last task, the queueing and
    /// reading of one task, and how many fills that was.
    void take_fill_stats(double& fill_ms, double& fill_max_ms, double& claim_ms, double& read_ms, uint64_t& fills,
                         uint64_t& tasks) {
        std::lock_guard<std::mutex> g(mu);
        const uint64_t f = st_fills - seen_fills, fu = st_fill_us - seen_fill_us, t = st_tasks - seen_tasks;
        const uint64_t cu = st_claim_us - seen_claim_us, ru = st_read_us - seen_read_us;
        fill_ms = f ? (double) fu / (double) f / 1000.0 : 0.0;
        fill_max_ms = (double) st_fill_max_us / 1000.0;   // the batch's worst fill since the engine started
        claim_ms = t ? (double) cu / (double) t / 1000.0 : 0.0;
        read_ms = t ? (double) ru / (double) t / 1000.0 : 0.0;
        fills = f;
        tasks = t;
        seen_fill_us = st_fill_us;
        seen_fills = st_fills;
        seen_claim_us = st_claim_us;
        seen_read_us = st_read_us;
        seen_tasks = st_tasks;
    }
    /// The pieces' bytes read through the buffered descriptors, each from the mapping when its read fails.
    static void read_roles(const FilePiece* pc, int n, uint8_t* dst) {
        for (int i = 0; i < n; ++i) {
            const FilePiece& x = pc[i];
            if (!basalt::platform::pread_all(x.fd, dst + x.dst, x.bytes, x.offset))
                std::memcpy(dst + x.dst, x.mapped, (size_t) x.bytes);   // the mapping, when the read fails
        }
    }
    static void read_chunk(const Task& t) {
        // the bytes the roles need; the span may be rounded past them to a block, and past the file's end
        uint64_t need = 0;
        for (const FilePiece& x : t.pc) {
            const uint64_t s = std::max(t.ca, x.offset), e = std::min(t.cb, x.offset + x.bytes);
            if (s >= e) continue;   // a piece outside this chunk contributes nothing
            need = std::max(need, e - t.ca);
        }
        const uint64_t len = t.cb - t.ca;
        thread_local ChunkBuf cb;
        if (cb.cap < len) {
            basalt::platform::free_aligned(cb.data);
            cb.data = (uint8_t*) basalt::platform::alloc_aligned((size_t) len, 4096);
            cb.cap = cb.data != nullptr ? len : 0;
        }
        // one task may see a descriptor another task demoted between this batch's planning and its read
        const int fd = t.p.direct_live != nullptr ? t.p.direct_live->load(std::memory_order_relaxed) : t.p.direct;
        if (fd < 0) {
            read_roles(t.pc, 3, t.dst);
            return;
        }
        uint64_t done = 0;
        if (cb.data != nullptr) {
            while (done < len) {
                const int64_t got = basalt::platform::pread(fd, cb.data + done, (size_t) (len - done), t.ca + done);
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) break;
                done += (uint64_t) got;
            }
        }
        const bool whole = done >= need;   // a read that stops at the file's last block still delivers every role byte
        (whole ? chunks_ok : chunks_fallback)++;
        if (!whole) {
            demote_direct(t.p, "short chunk read");
            if (chunks_fallback.load() <= 3)
                basalt::log::warn("basalt", "direct chunk read short: %llu of %llu bytes at %llu (errno %d)", (unsigned long long) done,
                                  (unsigned long long) need, (unsigned long long) t.ca, errno);
        }
        for (const FilePiece& x : t.pc) {
            const uint64_t s = std::max(t.ca, x.offset), e = std::min(t.cb, x.offset + x.bytes);
            if (s >= e) continue;
            if (e - t.ca <= done) std::memcpy(t.dst + x.dst + (s - x.offset), cb.data + (s - t.ca), (size_t) (e - s));
            else std::memcpy(t.dst + x.dst + (s - x.offset), x.mapped + (s - x.offset), (size_t) (e - s));   // the mapping
        }
    }
    explicit RoleReaders(int n) {
        for (int i = 0; i < n; ++i) threads.emplace_back([this] { work(); });
    }
    ~RoleReaders() {
        finish();
        {
            std::lock_guard<std::mutex> g(mu);
            quit = true;
        }
        cv.notify_all();
        for (auto& t : threads) t.join();
    }
    static void read(const Task& t) {
        if (t.chunk) { read_chunk(t); return; }
        read_roles(&t.p, 1, t.dst);
    }
    void work() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return quit || (live && next < batch.size()); });
            if (quit) return;
            const Task& t = batch[next++];
            const auto tc = Clock::now();
            lk.unlock();
            read(t);
            const auto te = Clock::now();
            lk.lock();
            st_claim_us += us_of(tc - t0);
            st_read_us += us_of(te - tc);
            ++st_tasks;
            --left;
            if (busy != nullptr) busy->fetch_sub(1, std::memory_order_acq_rel);
            if (--left_of[(size_t) t.blob] == 0) {
                const uint64_t d = us_of(te - t0);
                st_fill_us += d;
                ++st_fills;
                if (d > st_fill_max_us) st_fill_max_us = d;
                done_cv.notify_all();
            }
        }
    }
    // the caller fills `batch` and `left_of` (its tasks per blob), then starts it
    void start() {
        std::lock_guard<std::mutex> g(mu);
        next = 0;
        left = batch.size();
        if (busy != nullptr) busy->fetch_add((int) left, std::memory_order_acq_rel);
        live = true;
        t0 = Clock::now();
        cv.notify_all();
    }
    void wait(int i) {
        std::unique_lock<std::mutex> lk(mu);
        if (i >= 0 && (size_t) i < left_of.size()) done_cv.wait(lk, [&] { return left_of[(size_t) i] == 0; });
    }
    bool ready(int i) {
        std::lock_guard<std::mutex> g(mu);
        return i < 0 || (size_t) i >= left_of.size() || left_of[(size_t) i] == 0;
    }
    // every task read, the batch emptied for the next
    void finish() {
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return left == 0; });
        live = false;
        batch.clear();
        left_of.clear();
        next = 0;
    }
    std::vector<Task> batch;    // written by the caller between finish() and start()
    std::vector<int> left_of;   // per blob, its tasks not yet read
    size_t next = 0, left = 0;
    bool live = false, quit = false;   // live: between start() and finish(), the only time a task is claimed
    std::atomic<int>* busy = nullptr;   // the needed reads not yet done (the read-ahead yields to them)
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::vector<std::thread> threads;
};

// The read-ahead's threads: each takes one queued chunk of a predicted blob and reads it into the blob's cache slot.
// The queue is ordered by target layer (the nearest first).  The needed reads go first: while any is in flight
// (`busy`), at most `cap_busy` chunks of the read-ahead are, else `cap_idle`; a promoted blob (a layer asked for it
// while it was still queued) goes to the front and ignores the caps.  A slot's chunks left (`left`, owned by the
// source) reach 0 when its blob is whole; a queued blob none of whose chunks has started can be dropped.
struct FileExpertSource::AheadReaders {
    struct Item {
        RoleReaders::Task t;
        int slot = -1;
        int64_t layer = 0;
        bool urgent = false;
    };
    AheadReaders(int n, std::atomic<int>* l, size_t slots, const std::atomic<int>* b, int cb, int ci)
        : left(l), started(slots, 0), busy(b), cap_busy(cb), cap_idle(ci) {
        for (int i = 0; i < n; ++i) threads.emplace_back([this] { work(); });
    }
    ~AheadReaders() {
        {
            std::lock_guard<std::mutex> g(mu);
            quit = true;
            for (const Item& it : q) left[it.slot].store(0, std::memory_order_release);
            q.clear();
        }
        cv.notify_all();
        for (auto& t : threads) t.join();
    }
    bool may_start() const {
        if (q.empty()) return false;
        if (q.front().urgent) return true;
        return inflight < (busy->load(std::memory_order_acquire) > 0 ? cap_busy : cap_idle);
    }
    void work() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            // a needed read ending does not signal here: a gated reader looks again every 200 us
            cv.wait_for(lk, std::chrono::microseconds(200), [&] { return quit || may_start(); });
            if (quit) return;
            if (!may_start()) continue;
            const Item it = q.front();
            q.pop_front();
            started[(size_t) it.slot] = 1;
            ++inflight;
            lk.unlock();
            RoleReaders::read(it.t);
            lk.lock();
            --inflight;
            if (left[it.slot].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                started[(size_t) it.slot] = 0;
                done_cv.notify_all();
            }
            cv.notify_one();
        }
    }
    void push(const std::vector<Item>& items) {
        if (items.empty()) return;
        {
            std::lock_guard<std::mutex> g(mu);
            for (const Item& it : items) {   // after every item of its layer or a nearer one
                auto at = q.end();
                while (at != q.begin() && !(at - 1)->urgent && (at - 1)->layer > it.layer) --at;
                q.insert(at, it);
            }
        }
        cv.notify_all();
    }
    /// Moves the queued chunks of `slot` to the front, past the caps.
    void promote(int slot) {
        {
            std::lock_guard<std::mutex> g(mu);
            std::deque<Item> mine, rest;
            for (Item& it : q) (it.slot == slot ? mine : rest).push_back(it);
            if (mine.empty()) return;
            size_t u = 0;
            while (u < rest.size() && rest[u].urgent) ++u;
            q.clear();
            for (size_t i = 0; i < u; ++i) q.push_back(rest[i]);
            for (Item& it : mine) { it.urgent = true; q.push_back(it); }
            for (size_t i = u; i < rest.size(); ++i) q.push_back(rest[i]);
            ++promoted;
        }
        cv.notify_all();
    }
    void wait(int slot) {
        if (left[slot].load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return left[slot].load(std::memory_order_acquire) == 0; });
    }
    bool ready(int slot) const { return left[slot].load(std::memory_order_acquire) == 0; }
    /// Removes the queued chunks of each slot `drop(slot)` names whose read has not started; their slots go to `freed`.
    template <class F> void cancel(F drop, std::vector<int>& freed) {
        std::lock_guard<std::mutex> g(mu);
        size_t w = 0;
        for (size_t r = 0; r < q.size(); ++r) {
            const int sl = q[r].slot;
            if (started[(size_t) sl] == 0 && drop(sl)) {
                if (left[sl].exchange(0, std::memory_order_acq_rel) != 0) freed.push_back(sl);
                continue;
            }
            q[w++] = q[r];
        }
        q.resize(w);
    }
    std::atomic<int>* left;
    std::vector<uint8_t> started;   ///< per slot: one of its chunks was taken (under mu)
    const std::atomic<int>* busy;
    int cap_busy, cap_idle, inflight = 0;
    uint64_t promoted = 0;
    std::deque<Item> q;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::vector<std::thread> threads;
};

FileExpertSource::~FileExpertSource() { ahead_readers_.reset(); role_readers_.reset(); advise_worker_.reset(); close(); }

bool FileExpertSource::open(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err) {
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
    if (direct_want_ > 0 && fd_ >= 0) {   // the application cache: the blobs it reads come unbuffered from the pack
        plain_direct_ = platform::open_unbuffered(path);
        uint64_t dev = 0, ino = 0, ddev = 0, dino = 0;
        if (plain_direct_ >= 0 && (!platform::file_identity(fd_, dev, ino) ||
                                   !platform::file_identity(plain_direct_, ddev, dino) || dev != ddev || ino != dino)) {
            platform::close_fd(plain_direct_);   // not the open file (replaced between the opens): no cache
            plain_direct_ = -1;
        }
        plain_direct_live_ = std::make_shared<std::atomic<int>>(plain_direct_);
        for (const uint64_t b : layer_blob_bytes_) stage_bytes_ = std::max(stage_bytes_, b);
        direct_init();
    }
    return true;
}

void FileExpertSource::close() {
    ahead_readers_.reset();   // its reads land in the cache's slots
    ahead_left_.reset();
    ahead_slot_.clear();
    if (role_readers_) role_readers_->finish();
    repin_join();
    for (StageSlot& s : stage_)
        if (s.data != nullptr) basalt::platform::free_aligned(s.data);
    stage_.clear();
    if (direct_arena_ != nullptr) basalt::platform::free_aligned(direct_arena_);
    direct_arena_ = nullptr;
    if (lend_arena_ != nullptr) {
        if (lend_pinned_) (void) cudaHostUnregister(lend_arena_);
        basalt::platform::free_aligned(lend_arena_);
    }
    lend_arena_ = nullptr;
    lend_bytes_ = 0;
    lend_first_ = 0;
    lent_ = false;
    lend_pinned_ = false;
    direct_slots_.clear();
    direct_of_.clear();
    lru_head_.clear();
    lru_tail_.clear();
    direct_class_.clear();
    direct_layer_ = -1;
    direct_gen_ = 0;
    stage_of_.clear();
    stage_layer_ = -1;
    stage_gen_ = 0;
    if (complement_arena_ != nullptr) {
        if (complement_pinned_ && !complement_partial_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_partial_) unregister_complement();
            if (complement_locked_ > 0)
                basalt::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
            if (complement_allocation_.data()) complement_allocation_.reset();
            else basalt::platform::free_aligned(complement_arena_);
        }
    }
    if (top_arena_ != nullptr) {
        if (top_pinned_) (void) cudaFreeHost(top_arena_);
        else {
            if (top_locked_ > 0) basalt::platform::unlock_resident(top_arena_, top_locked_);
            std::free(top_arena_);
        }
    }
    for (const detail::HomeRegion& r : homes_) {
        if (r.pinned) (void) cudaFreeHost(r.arena);
        else {
            if (r.locked > 0) basalt::platform::unlock_resident(r.arena, r.locked);
            std::free(r.arena);
        }
    }
    homes_.clear();
    homes_pending_.clear();
    homes_next_ = 0;
    top_arena_ = nullptr;
    top_device_ = nullptr;
    top_bytes_ = top_locked_ = 0;
    top_pinned_ = false;
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    staged_.clear();
    exchanges_ = 0;
    spare_free_.clear();
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_slice_at_.clear();
    complement_slice_dev_.clear();
    complement_bytes_ = 0;
    complement_offsets_.clear();
    ++places_gen_;
    complement_pinned_ = false;
    unpinned_ = false;
    pin_units_.clear();
    pin_state_.reset();
    complement_partial_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    ram_reads_.store(0);
    file_read_bytes_.store(0);
    file_us_.store(0);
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
    reads_ = 0;
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    std::memcpy(dst, b, (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer));
    return true;
}

bool ExpertSource::layer_blobs_start(int64_t layer, const int32_t* experts, int n, const uint8_t** out, bool* pending) {
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        ok &= (out[i] = blob(layer, experts[i])) != nullptr;
        pending[i] = false;
    }
    return ok;
}

bool FileExpertSource::open_extents(std::string& err) {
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
    for (const uint64_t b : layer_blob_bytes_) stage_bytes_ = std::max(stage_bytes_, b);   // a staging slot holds any blob
    basalt::log::info("basalt generate", "EXL3 experts read in place from %zu safetensors files (experts.idx)",
                      lay.ext_paths.size());
    direct_init();
    return true;
}

// The application cache: one arena of blob slots, and no OS file cache: the files' cached pages are dropped here and
// every read of the slots is unbuffered.  A slot is the size of its layer's blob (rounded to a page), so a pack whose
// layers have blobs of several sizes keeps a region per size, each with its own LRU, and no slot is padded to the
// largest blob; every layer gets the same number of slots.
void FileExpertSource::direct_init() {
    const uint64_t want = direct_want_;
    if (want == 0 || stage_bytes_ == 0) return;
    bool refused = ext_maps_.empty() && plain_direct_ < 0;
    for (const ExtMap& m : ext_maps_) refused = refused || m.direct < 0;
    if (refused) {
        basalt::log::warn("basalt", "--direct-cache-gib: the file system refuses unbuffered reads; cache off");
        return;
    }
    std::vector<uint64_t> cls_bytes, cls_slots;
    uint64_t k = 0;
    if (!detail::make_direct_cache_plan(layer_blob_bytes_, want, direct_class_, cls_bytes, cls_slots, k)) return;
    uint64_t n = 0, total = 0;
    for (size_t c = 0; c < cls_bytes.size(); ++c) {
        n += cls_slots[c];
        total += cls_slots[c] * cls_bytes[c];
    }
    if (n < 16) { direct_class_.clear(); return; }
    uint8_t* arena = (uint8_t*) basalt::platform::alloc_aligned((size_t) total, 2u << 20);
    if (arena == nullptr) {
        direct_class_.clear();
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
        if (detail::make_direct_cache_plan(layer_blob_bytes_, lend_want_, seg_class, seg_bytes, seg_n, seg_k) &&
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
    direct_arena_ = arena;
    lend_first_ = (size_t) n;
    direct_slots_.assign((size_t) (n + seg_total), StageSlot{});
    ahead_left_.reset(new std::atomic<int>[(size_t) (n + seg_total)]);
    for (uint64_t j = 0; j < n + seg_total; ++j) ahead_left_[j].store(0, std::memory_order_relaxed);
    lru_head_.assign(cls_bytes.size(), -1);
    lru_tail_.assign(cls_bytes.size(), -1);
    std::string sizes;
    uint8_t* at = arena;
    size_t i = 0;
    for (size_t c = 0; c < cls_bytes.size(); ++c) {
        for (uint64_t j = 0; j < cls_slots[c]; ++j, ++i) {
            direct_slots_[i].data = at;
            direct_slots_[i].cls = (int) c;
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
            direct_slots_[i].data = at;
            direct_slots_[i].cls = (int) c;
            at += cls_bytes[c];
            lru_push_front((int) i);
        }
    direct_of_.reserve((size_t) (n + seg_total) * 2);
    for (const ExtMap& m : ext_maps_) basalt::platform::advise_dontneed(m.fd, 0, 0);
    if (ext_maps_.empty()) basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
    uint64_t seg_used = 0;
    for (size_t c = 0; c < cls_bytes.size(); ++c) seg_used += seg_slots[c] * cls_bytes[c];
    basalt::log::info("basalt generate", "application expert cache: %llu slots (%s; %llu per layer), %.2f GiB, unbuffered reads%s",
                      (unsigned long long) (n + seg_total), sizes.c_str(), (unsigned long long) (k + (seg_total ? seg_total * k / n : 0)),
                      (double) (total + seg_used) / 1073741824.0,
                      lend_arena_ != nullptr ? (", " + std::to_string((unsigned long long) seg_total) +
                                                " of them in RAM a long prompt borrows for its rows").c_str() : "");
}

// A layer-major prompt's rows: the segment's slots leave the LRU (no claim finds them) once no read lands in them, and
// come back empty at the oldest end.
void* FileExpertSource::lend(uint64_t bytes) {
    if (lend_arena_ == nullptr || lent_ || bytes > lend_bytes_) return nullptr;
    if (!lend_pinned_) {
        if (cudaHostRegister(lend_arena_, (size_t) lend_bytes_, cudaHostRegisterPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt", "application expert cache: its %.2f GiB segment could not be page-locked; the "
                              "prompt rows get their own RAM", (double) lend_bytes_ / 1073741824.0);
            return nullptr;
        }
        lend_pinned_ = true;
    }
    if (role_readers_) role_readers_->finish();
    std::lock_guard<std::recursive_mutex> dl(direct_mu_);
    // only the segment's slots that overlap the bytes lent are emptied; the others keep their blobs and stay in use
    const uint8_t* lent_end = lend_arena_ + bytes;
    lent_slots_.clear();
    for (size_t i = lend_first_; i < direct_slots_.size(); ++i)
        if (direct_slots_[i].data < lent_end) lent_slots_.push_back((int) i);
    const auto lent_slot = [&](int sl) {
        return (size_t) sl >= lend_first_ && direct_slots_[(size_t) sl].data < lent_end;
    };
    if (ahead_readers_) {
        std::vector<int> freed;
        ahead_readers_->cancel(lent_slot, freed);
        for (const int i : lent_slots_) ahead_readers_->wait(i);   // a chunk already started
    }
    for (const int i : lent_slots_) {
        StageSlot& v = direct_slots_[(size_t) i];
        if (v.key >= 0) {
            const auto old = direct_of_.find(v.key);
            if (old != direct_of_.end() && old->second == i) direct_of_.erase(old);
        }
        v.key = -1;
        v.ahead = false;
        lru_unlink(i);
    }
    lent_ = true;
    return lend_arena_;
}

bool FileExpertSource::in_ram(int64_t layer, int64_t expert) {
    if (resident_blob(layer, expert) != nullptr) return true;
    if (!direct_on()) return false;
    std::lock_guard<std::recursive_mutex> dl(direct_mu_);
    const int64_t key = layer * n_expert_ + expert;
    const auto held = direct_of_.find(key);
    return held != direct_of_.end() && direct_slots_[held->second].key == key;
}

void FileExpertSource::return_lent() {
    std::lock_guard<std::recursive_mutex> dl(direct_mu_);
    if (!lent_) return;
    for (const int i : lent_slots_) lru_push_back(i);
    lent_slots_.clear();
    lent_ = false;
}

void FileExpertSource::lru_push_back(int i) {
    StageSlot& s = direct_slots_[(size_t) i];
    int& tail = lru_tail_[(size_t) s.cls];
    s.next = -1;
    s.prev = tail;
    if (tail >= 0) direct_slots_[(size_t) tail].next = i;
    tail = i;
    if (lru_head_[(size_t) s.cls] < 0) lru_head_[(size_t) s.cls] = i;
}

void FileExpertSource::lru_unlink(int i) {
    StageSlot& s = direct_slots_[(size_t) i];
    if (s.prev >= 0) direct_slots_[(size_t) s.prev].next = s.next; else lru_head_[(size_t) s.cls] = s.next;
    if (s.next >= 0) direct_slots_[(size_t) s.next].prev = s.prev; else lru_tail_[(size_t) s.cls] = s.prev;
    s.prev = s.next = -1;
}

void FileExpertSource::lru_push_front(int i) {
    StageSlot& s = direct_slots_[(size_t) i];
    int& head = lru_head_[(size_t) s.cls];
    s.prev = -1;
    s.next = head;
    if (head >= 0) direct_slots_[(size_t) head].prev = i;
    head = i;
    if (lru_tail_[(size_t) s.cls] < 0) lru_tail_[(size_t) s.cls] = i;
}

const uint8_t* FileExpertSource::ext_role(int64_t layer, int64_t expert, int r, uint64_t& bytes) const {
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

int FileExpertSource::pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const {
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

int FileExpertSource::file_pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const {
    // a mapped pack too once its blobs are read as pieces (the cache): a blob() of one would read it on the caller's
    // thread into the cache, where the mapping's pointer cost nothing
    if (!reads_pieces()) return 0;
    // a blob held in RAM is not read from the files
    if (complement_ready_ && layer >= 0 && expert >= 0 && layer < n_layers_ && expert < n_expert_) {
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (complement_offsets_[index] != kNoComplement || (!override_.empty() && override_[index] != nullptr)) return 0;
    }
    const int np = pieces(layer, expert, out);
    if (np == 3 && ext_maps_.empty()) {   // a mapped pack's thirds lie one after another: one range
        out[0].bytes += out[1].bytes + out[2].bytes;
        return 1;
    }
    return np;
}

bool FileExpertSource::copy_from_files(int64_t layer, int64_t expert, uint8_t* dst) const {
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

FileExpertSource::StageSlot* FileExpertSource::stage_claim(int64_t layer, int64_t expert, bool& fill) {
    fill = false;
    if (layer != stage_layer_) {
        stage_layer_ = layer;
        ++stage_gen_;
    }
    const int64_t key = layer * n_expert_ + expert;
    const auto held = stage_of_.find(key);
    if (held != stage_of_.end() && stage_[held->second].key == key) {   // still staged: the same bytes, no read
        stage_[held->second].gen = stage_gen_;
        return &stage_[held->second];
    }
    // the slot to fill: the one asked for longest ago among those no blob is needed from any more, else a new one
    size_t pick = stage_.size();
    for (size_t i = 0; i < stage_.size(); ++i)
        if (stage_[i].gen + kStageAge <= stage_gen_ && (pick == stage_.size() || stage_[i].gen < stage_[pick].gen)) pick = i;
    if (pick == stage_.size()) {
        StageSlot fresh;
        fresh.data = (uint8_t*) basalt::platform::alloc_aligned((size_t) stage_bytes_, 4096);
        if (fresh.data == nullptr) return nullptr;
        std::memset(fresh.data, 0, (size_t) stage_bytes_);   // the padding after the roles reads as zeros
        stage_.push_back(fresh);
    }
    StageSlot& s = stage_[pick];
    if (s.key >= 0) {
        const auto old = stage_of_.find(s.key);
        if (old != stage_of_.end() && old->second == pick) stage_of_.erase(old);
    }
    s.key = key;
    s.gen = stage_gen_;
    stage_of_[key] = pick;
    fill = true;
    return &s;
}

// The application cache's claim: a hit moves the slot to the front of the LRU; a miss takes the oldest slot no blob of
// the last kStageAge layers is read from.  A generation is a change of layer between two needed claims (`count`): a
// read-ahead's claim for a later layer does not age the slots a layer in flight reads.
FileExpertSource::StageSlot* FileExpertSource::direct_claim(int64_t layer, int64_t expert, bool& fill, bool count) {
    fill = false;
    if (count && layer != direct_layer_) {
        direct_layer_ = layer;
        ++direct_gen_;
    }
    const int64_t key = layer * n_expert_ + expert;
    const auto held = direct_of_.find(key);
    if (held != direct_of_.end() && direct_slots_[held->second].key == key) {
        StageSlot& h = direct_slots_[held->second];
        h.gen = direct_gen_;
        if (count) ++direct_hits_;
        lru_unlink((int) held->second);
        lru_push_front((int) held->second);
        return &h;
    }
    int pick = lru_tail_[(size_t) direct_class_[(size_t) layer]];
    while (pick >= 0 && ((direct_slots_[(size_t) pick].key >= 0 && direct_slots_[(size_t) pick].gen + kStageAge > direct_gen_) ||
                         ahead_left_[(size_t) pick].load(std::memory_order_acquire) != 0))
        pick = direct_slots_[(size_t) pick].prev;   // a fresh slot (no key) is free at any generation; a slot being read is not
    if (pick < 0) return nullptr;
    StageSlot& v = direct_slots_[(size_t) pick];
    if (v.ahead) ++ahead_unused_;   // read ahead and never asked for
    v.ahead = false;
    if (v.key >= 0) {
        const auto old = direct_of_.find(v.key);
        if (old != direct_of_.end() && old->second == (size_t) pick) direct_of_.erase(old);
    }
    v.key = key;
    v.gen = direct_gen_;
    direct_of_[key] = (size_t) pick;
    lru_unlink(pick);
    lru_push_front(pick);
    if (count) ++direct_misses_;
    fill = true;
    return &v;
}

const uint8_t* FileExpertSource::staged_blob(int64_t layer, int64_t expert) {
    if (role_readers_) role_readers_->finish();   // a slot of the last batch is whole when blob() returns it
    std::unique_lock<std::recursive_mutex> dl(direct_mu_, std::defer_lock);
    if (direct_on()) {   // the application cache holds it: no read
        dl.lock();
        const int64_t key = layer * n_expert_ + expert;
        const auto h = direct_of_.find(key);
        if (h != direct_of_.end() && direct_slots_[h->second].key == key) {
            ++direct_blob_hits_;
            if (ahead_readers_) ahead_readers_->wait((int) h->second);
            return direct_slots_[h->second].data;
        }
        ++direct_blob_reads_;
    }
    bool fill = false;
    StageSlot* s = stage_claim(layer, expert, fill);
    if (s == nullptr) return nullptr;
    if (fill) {
        FilePiece dp[3];
        if (direct_on() && pieces(layer, expert, dp) == 3 && dp[0].direct >= 0 && dp[0].fd == dp[1].fd && dp[1].fd == dp[2].fd) {
            // one unbuffered read of the span, the roles copied into blob order (no mapped pages, no OS file cache)
            if (!read_file_pieces(dp, 3, s->data)) {
                stage_of_.erase(s->key);
                s->key = -1;
                return nullptr;
            }
        } else if (!copy_from_files(layer, expert, s->data)) {
            stage_of_.erase(s->key);
            s->key = -1;
            return nullptr;
        }
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    }
    return s->data;
}

bool FileExpertSource::layer_blobs_start(int64_t layer, const int32_t* experts, int n, const uint8_t** out,
                                         bool* pending) {
    std::lock_guard<std::recursive_mutex> dl(direct_mu_);
    if (role_readers_) role_readers_->finish();   // the last batch's slots may be reused below
    if (!reads_pieces() || layer < 0 || layer >= n_layers_)
        return ExpertSource::layer_blobs_start(layer, experts, n, out, pending);
    if (!role_readers_) {
        role_readers_.reset(new RoleReaders(kRoleReaders));
        role_readers_->busy = &demand_busy_;
    }
    auto& batch = role_readers_->batch;
    role_readers_->left_of.assign((size_t) n, 0);
    ahead_slot_.assign((size_t) n, -1);
    if (ahead_readers_) ahead_cancel(layer, experts, n);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        out[i] = nullptr;
        pending[i] = false;
        const int64_t e = experts[i];
        if (e < 0 || e >= n_expert_) {
            ok = false;
            continue;
        }
        if (const uint8_t* r = resident_blob(layer, e)) {   // RAM: no read

            if (complement_offsets_[(size_t) layer * (size_t) n_expert_ + (size_t) e] != kNoComplement)
                ram_reads_.fetch_add(1, std::memory_order_relaxed);
            out[i] = r;
            ++reads_;
            continue;
        }
        bool fill = false;
        StageSlot* s = direct_on() ? direct_claim(layer, e, fill) : stage_claim(layer, e, fill);
        FilePiece p[3];
        if (s != nullptr && fill && pieces(layer, e, p) != 3) {
            (direct_on() ? direct_of_ : stage_of_).erase(s->key);
            s->key = -1;
            s = nullptr;
        }
        if (s == nullptr) {
            ok = false;
            continue;
        }
        if (!fill && direct_on()) {   // in the cache: maybe read ahead, maybe still being read
            const int si = (int) (s - direct_slots_.data());
            if (s->ahead) {
                s->ahead = false;
                ++ahead_used_;
            }
            if (ahead_readers_ && !ahead_readers_->ready(si)) {
                ahead_slot_[(size_t) i] = si;
                pending[i] = true;
                ++ahead_late_;
                ahead_readers_->promote(si);
            }
        }
        if (fill && direct_on() && p[0].direct >= 0 && p[1].direct >= 0 && p[2].direct >= 0 &&
            p[0].fd == p[1].fd && p[1].fd == p[2].fd) {
            // one aligned span of the file holds the three roles: read it unbuffered in kDirectChunks parts side by
            // side, each part scattered into the blob's role order
            uint64_t lo = ~0ull, hi = 0;
            for (const FilePiece& x : p) { lo = std::min(lo, x.offset); hi = std::max(hi, x.offset + x.bytes); }
            const uint64_t alo = lo & ~4095ull, ahi = (hi + 4095ull) & ~4095ull;
            const uint64_t per = (((ahi - alo) / kDirectChunks) + 4095ull) & ~4095ull;
            int nchunk = 0;
            for (uint64_t a = alo; a < ahi; a += per) {
                RoleReaders::Task t;
                t.p = p[0];
                t.dst = s->data;
                t.blob = i;
                t.chunk = true;
                t.ca = a;
                t.cb = std::min(ahi, a + per);
                t.pc[0] = p[0], t.pc[1] = p[1], t.pc[2] = p[2];
                batch.push_back(t);
                ++nchunk;
            }
            role_readers_->left_of[(size_t) i] = nchunk;
            pending[i] = true;
            file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        } else if (fill) {
            for (const FilePiece& x : p) batch.push_back({x, s->data, i});
            role_readers_->left_of[(size_t) i] = 3;
            pending[i] = true;
            file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
        }
        if (complement_ready_) file_reads_.fetch_add(1, std::memory_order_relaxed);
        ++reads_;
        out[i] = s->data;
    }
    role_readers_->start();
    if (direct_on() && direct_hits_ + direct_misses_ > 0 && (direct_hits_ + direct_misses_) / 9600 != (direct_hits_ + direct_misses_ - (uint64_t) n) / 9600) {
        double f_ms = 0, f_max = 0, q_ms = 0, r_ms = 0;
        uint64_t f_n = 0, t_n = 0;
        role_readers_->take_fill_stats(f_ms, f_max, q_ms, r_ms, f_n, t_n);
        basalt::log::info("basalt", "application cache: %llu hits, %llu misses (%.1f%% hit); GPU-cache fills: %llu from it, %llu read; chunks %llu ok, %llu short; fills %.2f ms issue->ready (max %.2f, %llu), queue %.2f + read %.2f ms/task (%llu)", (unsigned long long) direct_hits_,
                          (unsigned long long) direct_misses_, 100.0 * (double) direct_hits_ / (double) (direct_hits_ + direct_misses_),
                          (unsigned long long) direct_blob_hits_, (unsigned long long) direct_blob_reads_,
                          (unsigned long long) RoleReaders::chunks_ok.load(), (unsigned long long) RoleReaders::chunks_fallback.load(),
                          f_ms, f_max, (unsigned long long) f_n, q_ms, r_ms, (unsigned long long) t_n);
        if (ahead_issued_ > 0)
            basalt::log::info("basalt", "read-ahead: %llu blobs read ahead, %llu asked for (%llu of them still being read), "
                              "%llu dropped unread, %llu evicted unused, %llu promoted", (unsigned long long) ahead_issued_,
                              (unsigned long long) ahead_used_, (unsigned long long) ahead_late_,
                              (unsigned long long) ahead_cancelled_, (unsigned long long) ahead_unused_,
                              (unsigned long long) ahead_readers_->promoted);
    }
    return ok;
}

void FileExpertSource::ahead_cancel(int64_t layer, const int32_t* experts, int n) {
    std::vector<int> freed;
    ahead_readers_->cancel([&](int sl) {
        const int64_t key = direct_slots_[(size_t) sl].key;
        if (key < 0) return true;
        const int64_t l = key / n_expert_, e = key % n_expert_;
        if (l > layer) return false;   // a later layer: still a prediction
        if (l == layer)
            for (int i = 0; i < n; ++i)
                if (experts[i] == e) return false;
        return true;
    }, freed);
    for (const int sl : freed) {
        StageSlot& v = direct_slots_[(size_t) sl];
        if (v.key >= 0) {
            const auto old = direct_of_.find(v.key);
            if (old != direct_of_.end() && old->second == (size_t) sl) direct_of_.erase(old);
        }
        v.key = -1;
        v.ahead = false;
        lru_unlink(sl);   // the oldest place: the next claim of its size takes it
        StageSlot& t = v;
        const int tail = lru_tail_[(size_t) t.cls];
        t.prev = tail;
        t.next = -1;
        if (tail >= 0) direct_slots_[(size_t) tail].next = sl; else lru_head_[(size_t) t.cls] = sl;
        lru_tail_[(size_t) t.cls] = sl;
        ++ahead_cancelled_;
    }
}

void FileExpertSource::read_ahead(int64_t layer, const int32_t* experts, int n) {
    if (!direct_on() || !reads_pieces() || layer < 0 || layer >= n_layers_ || n <= 0) return;
    std::lock_guard<std::recursive_mutex> dl(direct_mu_);
    if (!ahead_readers_)
        ahead_readers_.reset(new AheadReaders(kAheadReaders, ahead_left_.get(), direct_slots_.size(), &demand_busy_,
                                              kAheadBesideNeeded, kAheadReaders));
    std::vector<AheadReaders::Item> items;
    for (int i = 0; i < n; ++i) {
        const int64_t e = experts[i];
        if (e < 0 || e >= n_expert_ || resident_blob(layer, e) != nullptr) continue;
        const int64_t key = layer * n_expert_ + e;
        const auto held = direct_of_.find(key);
        if (held != direct_of_.end() && direct_slots_[held->second].key == key) continue;   // cached or being read
        bool fill = false;
        StageSlot* s = direct_claim(layer, e, fill, false);
        if (s == nullptr || !fill) continue;
        FilePiece p[3];
        if (pieces(layer, e, p) != 3 || p[0].direct < 0 || p[1].direct < 0 || p[2].direct < 0 || p[0].fd != p[1].fd ||
            p[1].fd != p[2].fd) {
            direct_of_.erase(s->key);
            s->key = -1;
            continue;
        }
        const int si = (int) (s - direct_slots_.data());
        uint64_t lo = ~0ull, hi = 0;
        for (const FilePiece& x : p) { lo = std::min(lo, x.offset); hi = std::max(hi, x.offset + x.bytes); }
        const uint64_t alo = lo & ~4095ull, ahi = (hi + 4095ull) & ~4095ull;
        const uint64_t parts = std::max<uint64_t>(1, (ahi - alo + kAheadChunk / 2) / kAheadChunk);
        const uint64_t per = (((ahi - alo) / parts) + 4095ull) & ~4095ull;
        int nchunk = 0;
        for (uint64_t a = alo; a < ahi; a += per) {
            AheadReaders::Item it;
            it.layer = layer;
            it.t.p = p[0];
            it.t.dst = s->data;
            it.t.chunk = true;
            it.t.ca = a;
            it.t.cb = std::min(ahi, a + per);
            it.t.pc[0] = p[0], it.t.pc[1] = p[1], it.t.pc[2] = p[2];
            it.slot = si;
            items.push_back(it);
            ++nchunk;
        }
        ahead_left_[(size_t) si].store(nchunk, std::memory_order_release);
        s->ahead = true;
        ++ahead_issued_;
        file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    }
    ahead_readers_->push(items);
}

void FileExpertSource::blob_wait(int i) {
    if (i >= 0 && (size_t) i < ahead_slot_.size() && ahead_slot_[(size_t) i] >= 0) {
        ahead_readers_->wait(ahead_slot_[(size_t) i]);
        return;
    }
    if (role_readers_) role_readers_->wait(i);
}

bool FileExpertSource::blob_ready(int i) {
    if (i >= 0 && (size_t) i < ahead_slot_.size() && ahead_slot_[(size_t) i] >= 0) return ahead_readers_->ready(ahead_slot_[(size_t) i]);
    return !role_readers_ || role_readers_->ready(i);
}

namespace {
// One thread's span buffer.  The stager's reader threads each keep one, so their span reads run side by side.
struct SpanBuffer {
    uint8_t* data = nullptr;
    uint64_t cap = 0;
    ~SpanBuffer() { basalt::platform::free_aligned(data); }
};
}  // namespace

bool read_file_pieces(const FilePiece* parts, int n, uint8_t* dst) {
    if (parts == nullptr || n <= 0 || dst == nullptr) return false;
    uint64_t lo = ~0ull, hi = 0;
    for (int p = 0; p < n; ++p) {
        lo = std::min(lo, parts[p].offset);
        hi = std::max(hi, parts[p].offset + parts[p].bytes);
    }
    // the span, rounded out to whole blocks for an unbuffered read
    const uint64_t alo = lo & ~4095ull, ahi = (hi + 4095ull) & ~4095ull;
    thread_local SpanBuffer span;
    if (span.cap < ahi - alo) {
        basalt::platform::free_aligned(span.data);
        span.data = (uint8_t*) basalt::platform::alloc_aligned((size_t) (ahi - alo), 4096);
        span.cap = span.data != nullptr ? ahi - alo : 0;
    }
    bool ok = span.data != nullptr;
    const int direct = parts[0].direct_live != nullptr ? parts[0].direct_live->load(std::memory_order_relaxed) : parts[0].direct;
    if (ok) {
        const int fd = direct >= 0 ? direct : parts[0].fd;
        // a file that ends inside the span gives a short read; the roles are whole once what they lie in is read
        uint64_t done = 0;
        while (done < ahi - alo) {
            const int64_t got = basalt::platform::pread(fd, span.data + done, (size_t) (ahi - alo - done), alo + done);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) break;
            done += (uint64_t) got;
        }
        ok = done >= hi - alo;
        if (!ok) demote_direct(parts[0], "short span read");
    }
    for (int p = 0; p < n; ++p) {
        const FilePiece& x = parts[p];
        if (ok) std::memcpy(dst + x.dst, span.data + (x.offset - alo), (size_t) x.bytes);
        else std::memcpy(dst + x.dst, x.mapped, (size_t) x.bytes);   // the mapping, when the read failed
    }
    return ok;
}

bool plan_cache_slots(LoadPlan& plan, ExpertSource& src, ExpertCache& cache, int device, const std::pair<int32_t, int32_t>* pairs,
                      const int32_t* slots, int64_t n, std::string& err) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    for (int64_t i = 0; i < n; ++i) {
        const auto [layer, expert] = pairs[i];
        uint8_t* dst = cache.device_slot(slots[i]);
        if (dst == nullptr) {
            err = "ExpertCache::fill_slot: slot " + std::to_string(slots[i]) + " is outside the arena";
            return false;
        }
        FilePiece pc[3];
        if (const int np = src.file_pieces(layer, expert, pc); np > 0) {   // EXL3: each role is read into its place
            for (int p = 0; p < np; ++p) {
                LoadItem part;
                part.bytes = pc[p].bytes;
                part.file = plan.file_fd(pc[p].fd);
                part.off = pc[p].offset;
                part.dev = dst + pc[p].dst;
                part.device = device;
                plan.add(part);
            }
            continue;
        }
        LoadItem it;
        it.bytes = lay.blob_bytes(layer);
        it.dev = dst;
        it.device = device;
        int fd = -1;
        uint64_t off = 0;
        if (src.file_extent(layer, expert, fd, off)) {
            it.file = plan.file_fd(fd);
            it.off = off;
        } else {   // held in RAM already: copied to the card, counted where it was read
            it.from = src.blob(layer, expert);
            it.count = 0;
            if (it.from == nullptr) {
                err = "expert blob " + std::to_string(layer) + "/" + std::to_string(expert) + " is not readable";
                return false;
            }
        }
        plan.add(it);
    }
    cache.note_filled(n);
    return true;
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if ((base_ == nullptr && ext_maps_.empty())) return false;
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        // an expert held in RAM is not read from the file
        if (complement_ready_ && complement_offsets_[(size_t) l * (size_t) n_expert_ + (size_t) e] != kNoComplement)
            continue;
        if (const uint8_t* b = mapped_blob(l, e)) basalt::platform::advise_willneed(b, layer_blob_bytes_[(size_t) l]);
        else   // EXL3: the blob's three ranges, in the files that hold them
            for (int r = 0; r < 3; ++r)
                if (uint64_t bytes = 0; const uint8_t* p = ext_role(l, e, r, bytes))
                    basalt::platform::advise_willneed(p, bytes);
    }
    return true;
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if ((base_ == nullptr && ext_maps_.empty()) || dst == nullptr || layer < 0 || expert < 0 ||
        layer >= n_layers_ || expert >= n_expert_)
        return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (complement_ready_) {
        const uint8_t* held = complement_offsets_[index] != kNoComplement
                                  ? host_at(complement_offsets_[index], bytes) : nullptr;
        if (held == nullptr && !override_.empty()) held = override_[index];
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

bool FileExpertSource::file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const {
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr || fd_ < 0) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    // a blob held in RAM (the complement, or a staged exchange) is not read from the file
    if (complement_ready_ && (complement_offsets_[index] != kNoComplement || (!override_.empty() && override_[index] != nullptr)))
        return false;
    fd = fd_;
    offset = file_off_ + (uint64_t) (b - base_);
    return true;
}

const uint8_t* FileExpertSource::mapped_blob(int64_t layer, int64_t expert) const {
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

bool FileExpertSource::pin_cache_complement(
    const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank) {
    LoadPlan reads;
    if (!plan_cache_complement(reads, cache, err, pin, additional_gpu_pairs, lend_from_slot, headroom_bytes, budget_bytes, rank))
        return false;
    Loader loader;
    if (!loader.run(reads, err)) {
        release_complement();
        return false;
    }
    return finish_complement(loader.unbuffered(), err);
}

bool FileExpertSource::plan_cache_complement(
    LoadPlan& load_plan, const ExpertCache& cache, std::string& err, bool pin,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs, int64_t lend_from_slot,
    uint64_t headroom_bytes, uint64_t budget_bytes, const std::vector<std::pair<int32_t, int32_t>>* rank,
    bool allow_empty) {
    err.clear();
    headroom_bytes = std::max(headroom_bytes, platform::ram_reserve());   // never lock into the reserve
    const auto pin_t0 = std::chrono::steady_clock::now();
    if (base_ == nullptr && ext_maps_.empty()) { err = "FileExpertSource: open the mapped experts before pinning a complement"; return false; }
    if (complement_ready_) { err = "FileExpertSource: the cache complement is already pinned"; return false; }
    if (!cache.valid()) { err = "FileExpertSource: the GPU expert cache is not open"; return false; }
    if (cache.fills() != cache.resident()) {
        err = "FileExpertSource: the GPU expert cache is not fully filled";
        return false;
    }
    const cudaError_t sync = cudaDeviceSynchronize();
    if (sync != cudaSuccess) {
        err = std::string("FileExpertSource: GPU expert cache is not ready: ") + cudaGetErrorString(sync);
        (void) cudaGetLastError();
        return false;
    }

    // Page-aligned slots let registration cut at any expert without splitting its GPU mapping.
    const uint64_t alignment = pin ? std::max<uint64_t>(1, platform::system_page_size()) : 1;
    const auto stride = [alignment](uint64_t bytes) { return detail::cache_complement_stride(bytes, alignment); };
    std::vector<uint64_t> layer_strides(layer_blob_bytes_.size());
    std::transform(layer_blob_bytes_.begin(), layer_blob_bytes_.end(), layer_strides.begin(), stride);
    // The GPU cache's experts, and the bytes each slot's expert takes here (for the lend region below).
    const int64_t n_slots = cache.slots();
    std::vector<std::pair<int32_t, int32_t>> primary_gpu_pairs;
    std::vector<int32_t> pair_slot;
    std::vector<uint64_t> slot_bytes((size_t) std::max<int64_t>(n_slots, 0), 0);
    std::vector<uint8_t> on_gpu((size_t) n_layers_ * (size_t) n_expert_, 0);   // held by the cache (counted when filled)
    primary_gpu_pairs.reserve((size_t) cache.resident());
    pair_slot.reserve((size_t) cache.resident());
    for (int64_t layer = 0; layer < n_layers_; ++layer) {
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const int32_t slot = cache.slot_of(layer, expert);
            if (slot == kNotResident) continue;
            primary_gpu_pairs.emplace_back((int32_t) layer, (int32_t) expert);
            on_gpu[(size_t) layer * (size_t) n_expert_ + (size_t) expert] = 1;
            pair_slot.push_back(slot);
            if (slot >= 0 && slot < n_slots) slot_bytes[(size_t) slot] = layer_strides[(size_t) layer];
        }
    }
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, primary_gpu_pairs,
                                            additional_gpu_pairs, offsets, bytes, err)) return false;
    const bool what_fits = budget_bytes == kResidentWhatFits;   // the soft mode's second try
    uint64_t budget_physical = 0;   // the RAM reading a budget was sized from (0: no budget)
    if (budget_bytes > 0) {
        // CS-T: a RAM budget.  The complement's experts in `rank` order (the expert profile, hottest first) while
        // they fit, the rest left on the mapped files; clamped to what the RAM has room for.
        uint64_t physical = 0;
        if (!available_memory_bytes(physical)) {
            err = "FileExpertSource: cannot determine available RAM for --resident-budget-gib";
            return false;
        }
        budget_physical = physical;
        const uint64_t room = ram_tier_room(physical, headroom_bytes, pin);
        if (budget_bytes > room) {
            if (what_fits)
                basalt::log::info("basalt", "FileExpertSource: RAM room for the complement: %.2f GiB (%.2f GiB available "
                                     "minus %.0f GiB reserve and the page tracking)",
                             (double) room / 1073741824.0, (double) physical / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0);
            else
                basalt::log::warn("basalt", "FileExpertSource: --resident-budget-gib %.2f is more than the RAM has room for "
                                     "(%.2f GiB available minus %.0f GiB reserve and the page tracking): %.2f GiB",
                             (double) budget_bytes / 1073741824.0, (double) physical / 1073741824.0,
                             (double) headroom_bytes / 1073741824.0, (double) room / 1073741824.0);
            budget_bytes = room;
        }
    }
    // The free places after the experts (see set_spares).  A swap takes a place of its layer's blob size and gives one
    // of the same size back, so each size keeps its own share of the n places: its layers' share, at least 8.
    std::vector<std::pair<uint64_t, int64_t>> spare_sizes;   // (blob bytes, places)
    uint64_t spare_bytes = 0;
    if (spares_want_ > 0 && n_layers_ > 0) {
        for (const uint64_t b : layer_blob_bytes_) {
            if (b == 0) continue;
            auto it = std::find_if(spare_sizes.begin(), spare_sizes.end(), [&](const auto& x) { return x.first == b; });
            if (it == spare_sizes.end()) spare_sizes.emplace_back(b, 1);
            else ++it->second;
        }
        for (auto& [b, n] : spare_sizes) {
            n = std::max<int64_t>(8, (spares_want_ * n + n_layers_ - 1) / n_layers_);
            spare_bytes += (uint64_t) n * stride(b);
        }
    }

    uint64_t lend_cap = std::numeric_limits<uint64_t>::max();   // the RAM the lend region and the spares may fill up to
    const uint64_t lend_room = what_fits ? 0 : detail::budget_lend_room(budget_bytes, bytes + spare_bytes);
    if (lend_room > 0) {
        // the budget holds every expert of the complement and the free places for the adaptive swaps: none is left to
        // the files, and the prompt path's lend region is kept in what the budget has left (a budget that holds the
        // experts but not the free places keeps them as before: the swaps would lose their places)
        basalt::log::info("basalt", "FileExpertSource: RAM budget %.2f GiB holds the %.2f GiB of experts the GPU cache does "
                             "not hold; the prompt path's lend region takes the rest of it",
                     (double) budget_bytes / 1073741824.0, (double) bytes / 1073741824.0);
        lend_cap = lend_room;
    } else if (budget_bytes > 0) {
        std::vector<uint64_t> ranked(offsets.size(), kNoComplement);
        uint64_t at = 0;
        int64_t held = 0;
        // The places have to fit in the RAM the budget may reach: pack the experts to the budget, but never past what
        // leaves the places room beside it.  A budget with room to spare beside it keeps its experts whole.
        uint64_t max_spare_blob = 0;
        for (const auto& [b, n] : spare_sizes) max_spare_blob = std::max(max_spare_blob, stride(b));
        const uint64_t pack_bytes = ram_tier_pack_bytes(
            budget_bytes, ram_tier_room(budget_physical, headroom_bytes, pin), spare_bytes, max_spare_blob);
        if (rank != nullptr)
            for (const auto& pr : *rank) {
                if (pr.first < 0 || pr.second < 0 || pr.first >= n_layers_ || pr.second >= n_expert_) continue;
                const size_t i = (size_t) pr.first * (size_t) n_expert_ + (size_t) pr.second;
                if (offsets[i] == kNoComplement || ranked[i] != kNoComplement) continue;   // on a GPU, or twice
                const uint64_t b = layer_strides[(size_t) pr.first];
                if (b > pack_bytes - at) continue;
                ranked[i] = at;
                at += b;
                ++held;
            }
        if (what_fits && held == 0) {
            if (!allow_empty) {   // nothing to keep - the caller's plain mmap fallback, not an empty copy
                err = "FileExpertSource: the RAM has no room for any expert of the complement";
                return false;
            }
            basalt::log::info("basalt", "FileExpertSource: the complement starts empty for a later top-up");
        }
        basalt::log::info("basalt", "FileExpertSource: RAM budget %.2f GiB: %lld of the %.2f GiB of experts the GPU cache does "
                             "not hold, by profile rank; the rest are read from the files",
                     (double) budget_bytes / 1073741824.0, (long long) held, (double) bytes / 1073741824.0);
        offsets.swap(ranked);
        bytes = at;
        lend_from_slot = -1;
    }

    const bool lend = lend_from_slot >= 0 && lend_from_slot < n_slots;
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (bytes > 0 || lend) {
        // with a budget, the reading it was sized from - a second reading a few MB lower (the engine's own allocations,
        // the file cache) could fail a budget the first one had clamped.  (A budget that leaves experts to the files turns
        // `lend` off.)
        uint64_t physical = budget_physical;
        if (physical == 0 && !available_memory_bytes(physical)) {
            err = "FileExpertSource: cannot determine available RAM for the resident-memory safety check";
            return false;
        }
        budget = std::min(ram_tier_room(physical, headroom_bytes, pin), lend_cap);
        if (bytes > budget) {
            char message[320];
            std::snprintf(message, sizeof message,
                          "FileExpertSource: resident complement %.2f GiB exceeds available RAM (%.2f GiB) minus the "
                          "%.0f GiB safety headroom",
                          (double) bytes / 1073741824.0, (double) physical / 1073741824.0,
                          (double) headroom_bytes / 1073741824.0);
            err = message;
            return false;
        }
    }
    // The prompt path's lend region: its slots' experts are streamed from here during a prompt and copied back into
    // their slots after it, so the ones that fit next to the free places are kept here too (from the last slot down:
    // a short prompt lends only the last few).  The rest keep the mapped-file fallback.
    int64_t keep_from = n_slots;
    if (lend) {
        bool spares_fit = false;
        keep_from = detail::choose_resident_room(slot_bytes, bytes, budget, lend_from_slot, spare_bytes, spares_fit);
        if (keep_from < 0) keep_from = n_slots;
        if (keep_from < n_slots) {
            std::vector<std::pair<int32_t, int32_t>> core;
            core.reserve(primary_gpu_pairs.size());
            for (size_t i = 0; i < primary_gpu_pairs.size(); ++i)
                if (pair_slot[i] < keep_from) core.push_back(primary_gpu_pairs[i]);
            if (!detail::make_cache_complement_plan(n_layers_, n_expert_, layer_strides, core,
                                                    additional_gpu_pairs, offsets, bytes, err)) return false;
        }
    }

    const uint64_t spare_at = bytes;
    if (bytes == 0 || bytes + spare_bytes > budget) {   // no room: an evicted expert has nowhere to go
        if (spares_want_ > 0 && bytes > 0)
            basalt::log::warn("basalt", "FileExpertSource: the adaptive swaps have no free place: the %.2f GiB of experts "
                                        "leave no room in the RAM budget for the %.2f GiB of places",
                         (double) bytes / 1073741824.0, (double) spare_bytes / 1073741824.0);
        spare_sizes.clear();
    } else bytes += spare_bytes;

    // The experts the GPU cache was filled from sit in the file cache and the mapping; give them back first, so the
    // arena below does not have to reclaim them while the drive is being read.
    if (bytes > 0) {
        if (base_ != nullptr) {
            (void) basalt::platform::drop_mapped_view(base_, mapped_bytes_, 0, mapped_bytes_);
            basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
        }
        for (const ExtMap& m : ext_maps_) {
            (void) basalt::platform::drop_mapped_view(m.base, m.bytes, 0, m.bytes);
            basalt::platform::advise_dontneed(m.fd, 0, m.bytes);
        }
    }

    // The copy is allocated here and given its pages by the reads that fill it; it is pinned once they have landed
    // (pin_landed_complement), so the RAM it holds grows with the pass instead of being held for the whole of it.
    RamAllocation allocation;
    void* arena = nullptr;
    const uint8_t* host = nullptr;
    bool register_arena = false;   ///< ordinary memory registered with the driver after its reads
    std::string note;
    // One alignment for both arena paths, so one call releases it whichever way it was chosen.
    constexpr size_t kArenaAlign = 2ull << 20;
    auto release = [&]() {   // nothing is pinned or locked before the reads
        if (arena == nullptr) return;
        if (allocation.data()) allocation.reset();
        else basalt::platform::free_aligned(arena);
        arena = nullptr;
    };
    if (bytes > 0) {
        basalt::log::info("basalt", "FileExpertSource: allocating %.2f GiB %s cache complement",
                     (double) bytes / 1073741824.0, pin ? "page-locked" : "pageable resident");
        if (pin) {
            // registered after the read
            if (allocation.allocate(bytes)) arena = allocation.data();
            if (arena != nullptr) {
                register_arena = true;
            } else {
                note = "no aligned memory for registration";
            }
        }
        if (arena == nullptr) {
            arena = basalt::platform::alloc_aligned((size_t) bytes, kArenaAlign);
            if (arena == nullptr) {
                err = "FileExpertSource: pageable resident complement allocation failed";
                return false;
            }
        }
        host = (const uint8_t*) arena;
    }

    const double alloc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_t0).count();
    for (int64_t layer = 0; layer < n_layers_; ++layer)
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[index] == kNoComplement) continue;
            const uint64_t blob_bytes = layer_blob_bytes_[(size_t) layer];
            FilePiece roles[3];
            const bool readable = ext_maps_.empty() ? mapped_blob(layer, expert) != nullptr : pieces(layer, expert, roles) == 3;
            if (offsets[index] > bytes || blob_bytes > bytes - offsets[index] || !readable) {
                err = "FileExpertSource: invalid blob bounds while building the cache complement";
                release();
                return false;
            }
        }
    std::vector<uint64_t> bounds;   // where a registration the driver refuses whole may be cut: blob starts
    if (register_arena) {
        std::vector<uint64_t> starts;
        for (uint64_t off : offsets) if (off != kNoComplement) starts.push_back(off);
        uint64_t at = spare_at;
        for (const auto& [blob, count] : spare_sizes)
            for (int64_t i = 0; i < count; ++i, at += stride(blob)) starts.push_back(at);
        bounds = ram_pin_slices(std::move(starts), ram_padded(bytes), alignment, 1ull << 30);
    }
    // Experts are read straight into the arena with unbuffered reads, so the file cache neither copies them nor
    // evicts anything; ranges that are not block-aligned, or a file system without unbuffered reads, take the mapped copy.
    // The GPU cache's experts kept here for the prompt path's loan are counted by its fill; experts left on the file are
    // not placed at all.
    const int load_file = ext_maps_.empty() ? (fd_ >= 0 ? load_plan.file_fd(fd_) : load_plan.file(path_)) : -1;   // the path when the descriptor did not open
    uint64_t read_bytes = 0;
    for (int64_t layer = 0; layer < n_layers_; ++layer)
        for (int64_t expert = 0; expert < n_expert_; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
            if (offsets[index] == kNoComplement) continue;
            if (!ext_maps_.empty()) {   // EXL3: each role is read from its checkpoint file into its place of the copy
                FilePiece roles[3];
                const int np = pieces(layer, expert, roles);
                for (int p = 0; p < np; ++p) {
                    LoadItem it;
                    it.file = load_plan.file_fd(roles[p].fd);
                    it.off = roles[p].offset;
                    it.bytes = roles[p].bytes;
                    it.host = (uint8_t*) host + offsets[index] + roles[p].dst;
                    it.count = on_gpu[index] ? 0 : it.bytes;
                    read_bytes += it.bytes;
                    load_plan.add(it);
                }
                continue;
            }
            LoadItem it;
            it.file = load_file;
            it.off = file_off_ + layer_offsets_[(size_t) layer] + (uint64_t) expert * layer_blob_bytes_[(size_t) layer];
            it.bytes = layer_blob_bytes_[(size_t) layer];
            it.host = (uint8_t*) host + offsets[index];
            it.count = on_gpu[index] ? 0 : it.bytes;
            read_bytes += it.bytes;
            load_plan.add(it);
        }
    pending_complement_ = PendingComplement{0, false, note, pin, pin_t0, alloc_s, read_bytes, lend, n_slots,
                                            lend_from_slot, additional_gpu_pairs.size(), arena != nullptr && pin,
                                            register_arena, std::move(bounds)};
    load_plan.after_reads([this](std::string&) { pin_landed_complement(); return true; });
    complement_arena_ = arena;
    complement_allocation_ = std::move(allocation);
    complement_host_ = host;
    complement_device_ = nullptr;
    complement_slice_at_.clear();
    complement_slice_dev_.clear();
    complement_bytes_ = bytes;
    complement_offsets_ = std::move(offsets);
    ++places_gen_;
    complement_pinned_ = false;
    complement_pin_limit_ = 0;
    complement_partial_ = false;
    complement_locked_ = 0;
    complement_lock_off_ = 0;
    complement_lent_slots_ = lend ? n_slots - keep_from : 0;
    spare_free_.clear();
    {
        uint64_t at = spare_at;
        for (const auto& [b, n] : spare_sizes)
            for (int64_t i = 0; i < n; ++i, at += stride(b)) spare_free_.emplace_back(at, b);
        if (!spare_sizes.empty())
            basalt::log::info("basalt", "FileExpertSource: %lld free places for the adaptive swaps (%zu blob sizes, %.0f MiB)",
                         (long long) spare_free_.size(), spare_sizes.size(), (double) (at - spare_at) / 1048576.0);
    }
    complement_ready_ = true;
    return true;
}

void FileExpertSource::pin_landed_complement() {
    PendingComplement& pc = pending_complement_;
    if (!pc.pin_after_reads) return;
    pc.pin_after_reads = false;
    void* arena = complement_arena_;
    const uint64_t bytes = complement_bytes_;
    const uint8_t* device = nullptr;
    uint64_t partial_pin = 0, locked = 0, lock_off = 0;
    std::vector<uint64_t> slice_at;
    std::vector<const uint8_t*> slice_dev;
    std::string& note = pc.note;
    const auto reg_t0 = std::chrono::steady_clock::now();
    if (pc.register_arena) {
        RamPin rp = pin_ram(complement_allocation_, pc.bounds, /*mapped=*/true, &device);
        partial_pin = std::min(bytes, rp.registered_bytes);
        lock_off = rp.lock_off;
        locked = rp.locked_bytes;
        slice_at = std::move(rp.slice_starts);
        slice_dev = std::move(rp.slice_devices);
        if (rp.sliced) {
            note = "registered " + std::to_string(partial_pin >> 20) + " MiB in " + std::to_string(slice_at.size()) +
                   " ranges";
            if (!rp.refused.empty()) note += "; CUDA registration refused (" + rp.refused + ")";
        } else if (device != nullptr) {
            note = "page-locked and mapped";
        } else {
            note = "page-locking refused (" + rp.refused + ")";
        }
        if (!rp.lock_note.empty()) note += "; " + rp.lock_note;
    } else {
        // no memory the driver could register: the copy is locked in the working set instead
        const basalt::platform::LockResult lr = basalt::platform::lock_resident((uint8_t*) arena, bytes);
        locked = lr.locked_bytes;
        note += (note.empty() ? "" : "; ") + lr.note;
    }
    pc.register_arena = false;
    pc.reg_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - reg_t0).count();
    complement_device_ = device;
    complement_slice_at_ = std::move(slice_at);
    complement_slice_dev_ = std::move(slice_dev);
    complement_pinned_ = partial_pin > 0 && bytes > 0;
    complement_pin_limit_ = partial_pin;
    complement_partial_ = partial_pin > 0;
    complement_locked_ = locked;
    complement_lock_off_ = lock_off;
}

uint64_t FileExpertSource::pin_pending() const {
    const PendingComplement& pc = pending_complement_;
    return pc.pin_after_reads && pc.register_arena ? complement_allocation_.capacity() : 0;
}

void FileExpertSource::release_complement() {
    if (complement_arena_ == nullptr) return;
    if (pending_complement_.pinned_ok) (void) cudaFreeHost(complement_arena_);
    else {
        if (complement_pin_limit_ > 0) {   // registered after the reads
            if (complement_slice_at_.empty()) (void) cudaHostUnregister(complement_arena_);
            else for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
        }
        if (complement_locked_ > 0) basalt::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
        if (complement_allocation_.data()) complement_allocation_.reset();
        else basalt::platform::free_aligned(complement_arena_);
    }
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_ready_ = false;
}

bool FileExpertSource::finish_complement(bool unbuffered, std::string& err) {
    err.clear();
    const PendingComplement& pc = pending_complement_;
    const std::string& note = pc.note;
    const bool pin = pc.pin;
    const bool lend = pc.lend;
    const int64_t n_slots = pc.n_slots, lend_from_slot = pc.lend_from_slot;
    if (!unbuffered) {
        if (base_ != nullptr) basalt::platform::advise_dontneed(fd_, file_off_, mapped_bytes_);
        for (const ExtMap& m : ext_maps_) basalt::platform::advise_dontneed(m.fd, 0, m.bytes);
    }
    basalt::log::info("basalt", "FileExpertSource: cache complement: allocation %.1f s, registration %.1f s, %.2f GB read in "
                 "the start's pass (%s)", pc.alloc_s, pc.reg_s, (double) pc.read_bytes / 1e9, unbuffered ? "unbuffered" : "buffered");
    // The GPU cache's experts are not in the complement: refilling a lent slot reads them through the view again.
    basalt::log::info("basalt", "FileExpertSource: %s cache complement ready: resident %.2f GiB, pinned %.2f GiB in %.0f s%s%s",
                 complement_pinned_ ? "mapped pinned" : pin ? "locked resident" : "pageable resident",
                 (double) resident_bytes() / 1073741824.0, (double) pinned_bytes() / 1073741824.0,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - pc.pin_t0).count(),
                 note.empty() ? "" : "; ", note.c_str());
    if (lend)
        basalt::log::info("basalt", "FileExpertSource: %lld of the prompt path's %lld lendable slots keep their experts in RAM "
                             "too%s", (long long) complement_lent_slots_, (long long) (n_slots - lend_from_slot),
                     complement_lent_slots_ < n_slots - lend_from_slot
                         ? " (the others are read from the file when lent: not enough RAM for them)" : "");
    if (pc.additional_gpu > 0) {
        basalt::log::info("basalt", "FileExpertSource: %zu experts held only by another GPU are not kept here (read from the "
                             "file when needed)",
                     pc.additional_gpu);
    }
    return true;
}

const uint8_t* FileExpertSource::host_at(uint64_t off, uint64_t bytes) const {
    if (off < complement_bytes_)
        return complement_host_ != nullptr && bytes <= complement_bytes_ - off ? complement_host_ + (size_t) off : nullptr;
    const uint64_t o2 = off - complement_bytes_;
    if (off >= homes_start() && !homes_.empty()) {
        const int r = detail::home_region_find(homes_, off, bytes);
        return r < 0 ? nullptr : (const uint8_t*) homes_[(size_t) r].arena + (size_t) (off - homes_[(size_t) r].base);
    }
    return top_arena_ != nullptr && o2 <= top_bytes_ && bytes <= top_bytes_ - o2 ? (const uint8_t*) top_arena_ + (size_t) o2
                                                                                 : nullptr;
}

// Main thread only, between requests, after wait_commit / apply_pending / xq_drain: no pool, keep-alive or read-ahead
// thread reads blob() or the offsets then.  Regions are appended in the offset space (homes_next_ only grows).
bool FileExpertSource::homes_take(const std::vector<std::pair<int32_t, int32_t>>& experts, std::string& err,
                                  std::vector<uint8_t*>& dst) {
    err.clear();
    dst.clear();
    if (!complement_ready_ || !homes_pending_.empty()) { err = "no resident copy to give homes to"; return false; }
    if (!staged_.empty()) { err = "an exchange is in flight"; return false; }
    uint64_t total = 0;
    for (const auto& [l, e] : experts) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) { err = "an expert outside the model"; return false; }
        total += layer_blob_bytes_[(size_t) l];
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
            bytes += layer_blob_bytes_[(size_t) experts[k + n++].first];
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
            homes_pending_.emplace_back((size_t) l * (size_t) n_expert_ + (size_t) e, r.base + at);
            dst.push_back((uint8_t*) r.arena + (size_t) at);
            at += layer_blob_bytes_[(size_t) l];
        }
        k += n;
    }
    return true;
}

void FileExpertSource::homes_commit() {
    for (const auto& [i, off] : homes_pending_)
        if (i < complement_offsets_.size()) complement_offsets_[i] = off;
    homes_pending_.clear();
    ++places_gen_;
}

void FileExpertSource::homes_abort() {
    homes_pending_.clear();
    (void) homes_reclaim();
}

bool FileExpertSource::home_release(int64_t layer, int64_t expert) {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start())
        return false;
    spare_free_.emplace_back(complement_offsets_[i], layer_blob_bytes_[(size_t) layer]);
    complement_offsets_[i] = kNoComplement;
    ++places_gen_;
    return true;
}

uint64_t FileExpertSource::homes_reclaim() {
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

uint64_t FileExpertSource::homes_compact() {
    if (!complement_ready_ || homes_.empty() || !homes_pending_.empty() || !staged_.empty() || exchange_live()) return 0;
    std::vector<std::pair<int32_t, int32_t>> live;
    uint64_t used = 0;
    for (size_t i = 0; i < complement_offsets_.size(); ++i) {
        if (complement_offsets_[i] == kNoComplement || complement_offsets_[i] < homes_start()) continue;
        const int32_t l = (int32_t) (i / (size_t) n_expert_);
        live.emplace_back(l, (int32_t) (i % (size_t) n_expert_));
        used += layer_blob_bytes_[(size_t) l];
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
        const size_t i = (size_t) live[k].first * (size_t) n_expert_ + (size_t) live[k].second;
        const uint64_t bytes = layer_blob_bytes_[(size_t) live[k].first];
        const uint8_t* from = host_at(complement_offsets_[i], bytes);
        if (from == nullptr) { homes_abort(); return 0; }
        std::memcpy(dst[k], from, (size_t) bytes);
    }
    homes_commit();
    (void) homes_reclaim();
    return held - homes_bytes();
}

bool FileExpertSource::exchange_live() const {
    return std::any_of(override_.begin(), override_.end(), [](const uint8_t* p) { return p != nullptr; });
}

uint64_t FileExpertSource::homes_bytes() const {
    uint64_t n = 0;
    for (const auto& r : homes_) n += r.bytes;
    return n;
}

uint64_t FileExpertSource::top_up(const std::vector<std::pair<int32_t, int32_t>>& rank,
                                  const std::function<bool(int32_t, int32_t)>& skip, bool pin, int64_t& count) {
    count = 0;
    if (!complement_ready_ || !ext_maps_.empty() || top_arena_ != nullptr || !override_.empty() || !staged_.empty()) return 0;
    basalt::platform::HostMemory hm;
    const uint64_t avail = basalt::platform::host_available_memory(hm) ? hm.available : 0;
    if (avail == 0) return 0;
    // the experts no tier holds; what of them stays in the file keeps the file cache's floor free beside the reserve
    uint64_t want = 0;
    for (int32_t l = 0; l < (int32_t) n_layers_; ++l)
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e)
            if (complement_offsets_[(size_t) l * (size_t) n_expert_ + (size_t) e] == kNoComplement && !skip(l, e))
                want += layer_blob_bytes_[(size_t) l];
    const uint64_t reserve = plan_reserve(basalt::platform::ram_reserve());
    const uint64_t room = ram_tier_room(avail, reserve + file_cache_keep(avail, reserve, pin, want, file_cache_), pin);
    // hottest first, as many as fit
    std::vector<std::pair<int32_t, int32_t>> pick;
    std::vector<uint64_t> at;
    std::vector<uint8_t> seen(complement_offsets_.size(), 0);
    uint64_t total = 0;
    auto consider = [&](int32_t l, int32_t e) {
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) return true;
        const size_t i = (size_t) l * (size_t) n_expert_ + (size_t) e;
        if (seen[i]) return true;
        seen[i] = 1;
        if (complement_offsets_[i] != kNoComplement || skip(l, e)) return true;
        const uint64_t b = layer_blob_bytes_[(size_t) l];
        if (b > room - total) return false;
        pick.emplace_back(l, e);
        at.push_back(total);
        total += b;
        return true;
    };
    bool more = true;
    for (const auto& pr : rank) if (!(more = consider(pr.first, pr.second))) break;
    for (int32_t l = 0; more && l < (int32_t) n_layers_; ++l)
        for (int32_t e = 0; more && e < (int32_t) n_expert_; ++e) more = consider(l, e);
    if (total == 0) return 0;
    void* arena = nullptr;
    const uint8_t* device = nullptr;
    bool pinned_ok = false;
    uint64_t locked = 0;
    if (pin && cudaHostAlloc(&arena, (size_t) total, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, arena, 0) == cudaSuccess && alias != nullptr) {
            device = (const uint8_t*) alias;
            pinned_ok = true;
        } else {
            (void) cudaFreeHost(arena);
            arena = nullptr;
        }
    }
    (void) cudaGetLastError();
    if (arena == nullptr) {
        arena = std::malloc((size_t) total);
        if (arena == nullptr) return 0;
        if (pin) locked = basalt::platform::lock_resident(arena, total).locked_bytes;
    }
    LoadPlan top_plan;
    const int top_file = fd_ >= 0 ? top_plan.file_fd(fd_) : top_plan.file(path_);
    for (size_t k = 0; k < pick.size(); ++k) {
        LoadItem it;
        it.file = top_file;
        it.off = file_off_ + layer_offsets_[(size_t) pick[k].first] +
                 (uint64_t) pick[k].second * layer_blob_bytes_[(size_t) pick[k].first];
        it.bytes = layer_blob_bytes_[(size_t) pick[k].first];
        it.host = (uint8_t*) arena + (size_t) at[k];
        it.count = 0;
        top_plan.add(it);
    }
    Loader top_loader;
    std::string read_err;
    if (!top_loader.run(top_plan, read_err)) {
        if (pinned_ok) (void) cudaFreeHost(arena);
        else {
            if (locked > 0) basalt::platform::unlock_resident(arena, locked);
            std::free(arena);
        }
        return 0;
    }
    top_arena_ = arena;
    top_device_ = device;
    top_bytes_ = total;
    top_locked_ = locked;
    top_pinned_ = pinned_ok;
    for (size_t k = 0; k < pick.size(); ++k)
        complement_offsets_[(size_t) pick[k].first * (size_t) n_expert_ + (size_t) pick[k].second] = complement_bytes_ + at[k];
    ++places_gen_;
    count = (int64_t) pick.size();
    return total;
}

bool FileExpertSource::has_resident(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    return index < complement_offsets_.size() && complement_offsets_[index] != kNoComplement;
}

bool FileExpertSource::resident_in_top_up(int64_t layer, int64_t expert) const {
    if (!has_resident(layer, expert)) return false;
    const uint64_t off = complement_offsets_[(size_t) layer * (size_t) n_expert_ + (size_t) expert];
    return off >= complement_bytes_ && off < homes_start();
}

bool FileExpertSource::reserve_exchanges(int64_t n, std::string& err) {
    err.clear();
    if (n <= xstage_cap_) return true;
    if (!staged_.empty()) { err = "FileExpertSource: exchange buffers are in use"; return false; }
    uint64_t blob = 0;
    for (const uint64_t b : layer_blob_bytes_) blob = std::max(blob, b);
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

uint8_t* FileExpertSource::spare_take(int64_t layer, uint64_t& off) {
    if (!complement_ready_ || layer < 0 || layer >= n_layers_) return nullptr;
    const uint64_t need = layer_blob_bytes_[(size_t) layer];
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

bool FileExpertSource::spare_land(int64_t layer, int64_t out, uint64_t off) {
    if (!complement_ready_ || layer < 0 || out < 0 || layer >= n_layers_ || out >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (i >= complement_offsets_.size() || complement_offsets_[i] != kNoComplement ||
        host_at(off, layer_blob_bytes_[(size_t) layer]) == nullptr) return false;
    complement_offsets_[i] = off;
    ++exchanges_;
    ++places_gen_;
    return true;
}

bool FileExpertSource::spare_release(int64_t layer, int64_t in) {
    if (!complement_ready_ || layer < 0 || in < 0 || layer >= n_layers_ || in >= n_expert_) return false;
    const size_t i = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    if (i >= complement_offsets_.size() || complement_offsets_[i] == kNoComplement) return false;
    spare_free_.emplace_back(complement_offsets_[i], layer_blob_bytes_[(size_t) layer]);
    complement_offsets_[i] = kNoComplement;
    ++places_gen_;
    return true;
}

uint64_t FileExpertSource::rerank_swap(int64_t layer, int64_t in, int64_t out) {
    if (!complement_ready_ || !direct_on() || layer < 0 || layer >= n_layers_ || in < 0 || out < 0 ||
        in >= n_expert_ || out >= n_expert_ || in == out)
        return 0;
    const size_t io = (size_t) (layer * n_expert_ + out), ii = (size_t) (layer * n_expert_ + in);
    if (io >= complement_offsets_.size() || complement_offsets_[io] == kNoComplement || complement_offsets_[ii] != kNoComplement)
        return 0;
    std::lock_guard<std::recursive_mutex> dl(direct_mu_);
    const int64_t key = layer * n_expert_ + in;
    const auto h = direct_of_.find(key);
    if (h == direct_of_.end()) return 0;
    const int sl = (int) h->second;
    StageSlot& v = direct_slots_[(size_t) sl];
    if (v.key != key || v.ahead || (ahead_left_ && ahead_left_[(size_t) sl].load(std::memory_order_acquire) != 0))
        return 0;
    const uint64_t off = complement_offsets_[io], bytes = layer_blob_bytes_[(size_t) layer];
    uint8_t* dst = (uint8_t*) host_at(off, bytes);
    if (dst == nullptr) return 0;
    std::memcpy(dst, v.data, (size_t) bytes);
    complement_offsets_[ii] = off;
    complement_offsets_[io] = kNoComplement;
    direct_of_.erase(h);
    v.key = -1;
    lru_unlink(sl);
    lru_push_back(sl);
    ++places_gen_;
    return bytes;
}

bool FileExpertSource::equals_file(int64_t layer, int64_t expert, const uint8_t* bytes) const {
    if (bytes == nullptr || layer < 0 || layer >= n_layers_) return false;
    std::vector<uint8_t> f((size_t) layer_blob_bytes_[(size_t) layer]);
    return copy_from_files(layer, expert, f.data()) && std::memcmp(f.data(), bytes, f.size()) == 0;
}

void FileExpertSource::spare_return(int64_t layer, uint64_t off) {
    if (layer >= 0 && layer < n_layers_) spare_free_.emplace_back(off, layer_blob_bytes_[(size_t) layer]);
}

uint8_t* FileExpertSource::exchange_buffer(int64_t q) const {
    if (xstage_ == nullptr || q < 0 || q >= xstage_cap_) return nullptr;
    return xstage_ + (size_t) q * (size_t) xstage_blob_;
}

bool FileExpertSource::stage_exchange(int64_t layer, int64_t in, int64_t out, int64_t q) {
    if (!has_resident(layer, in) || has_resident(layer, out) || exchange_buffer(q) == nullptr) return false;
    const size_t i_in = (size_t) layer * (size_t) n_expert_ + (size_t) in;
    const size_t i_out = (size_t) layer * (size_t) n_expert_ + (size_t) out;
    if (override_.empty()) override_.assign((size_t) blobs_, nullptr);
    if (override_[i_out] != nullptr) return false;
    for (const Exchange& x : staged_)
        if (x.in == i_in || x.q == q) return false;
    override_[i_out] = exchange_buffer(q);
    staged_.push_back({i_in, i_out, q, layer_blob_bytes_[(size_t) layer]});
    return true;
}

bool FileExpertSource::copy_exchanges(uint64_t max_bytes) {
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

int64_t FileExpertSource::commit_exchanges() {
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

const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if ((base_ == nullptr && ext_maps_.empty()) || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (complement_ready_) {
        result = complement_offsets_[index] != kNoComplement
                     ? host_at(complement_offsets_[index], layer_blob_bytes_[(size_t) layer]) : nullptr;
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (!override_.empty() && override_[index] != nullptr) {
            result = override_[index];
            from_files = false;
        }
    }
    if (from_files) {
        if (reads_pieces()) {
            result = staged_blob(layer, expert);   // the cache's slot, or the pieces read into a staging slot
            if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
        } else {
            result = mapped_blob(layer, expert);
            if (result != nullptr)
                file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
            if (complement_ready_ && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (result != nullptr) ++reads_;
    return result;
}

const uint8_t* FileExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (complement_offsets_[index] != kNoComplement)
        return host_at(complement_offsets_[index], layer_blob_bytes_[(size_t) layer]);
    return !override_.empty() ? override_[index] : nullptr;
}

// The RAM copy, else an application-cache slot that holds the blob whole; the map is the host thread's, so a lookup
// it holds the lock for is skipped.
const uint8_t* FileExpertSource::warm_blob(int64_t layer, int64_t expert) {
    if (const uint8_t* r = resident_blob(layer, expert)) return r;
    if (!direct_on() || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    std::unique_lock<std::recursive_mutex> dl(direct_mu_, std::try_to_lock);
    if (!dl.owns_lock()) return nullptr;
    const int64_t key = layer * n_expert_ + expert;
    const auto h = direct_of_.find(key);
    if (h == direct_of_.end() || direct_slots_[h->second].key != key) return nullptr;
    if (ahead_left_ && ahead_left_[h->second].load(std::memory_order_acquire) != 0) return nullptr;   // still read
    return direct_slots_[h->second].data;
}

// A helper thread issues the read-ahead so the caller never waits on the kernel.  The queue is bounded; a request
// that does not fit is dropped (the pages are then read on first touch, as without the advice).
struct FileExpertSource::AdviseWorker {
    explicit AdviseWorker(const FileExpertSource* s) : src(s), th([this] { run(); }) {}
    ~AdviseWorker() {
        { std::lock_guard<std::mutex> g(mu); stop = true; }
        cv.notify_one();
        th.join();
    }
    void run() {
        std::vector<std::pair<int32_t, int32_t>> batch;
        for (;;) {
            {
                std::unique_lock<std::mutex> g(mu);
                cv.wait(g, [this] { return stop || !q.empty(); });
                if (q.empty()) return;
                batch.swap(q);
            }
            (void) src->advise_pairs(batch.data(), (int64_t) batch.size());
            batch.clear();
        }
    }
    static constexpr size_t kMaxQueued = 512;
    const FileExpertSource* src;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::pair<int32_t, int32_t>> q;
    bool stop = false;
    std::thread th;
};

void FileExpertSource::advise_cpu(int64_t layer, const int32_t* ids, int64_t n) const {
    if ((base_ == nullptr && ext_maps_.empty()) || ids == nullptr || n <= 0) return;
    if (direct_on()) return;   // no OS file cache to warm
    std::call_once(advise_once_, [this] { advise_worker_.reset(new AdviseWorker(this)); });
    AdviseWorker& w = *advise_worker_;
    {
        std::lock_guard<std::mutex> g(w.mu);
        if (w.q.size() + (size_t) n > AdviseWorker::kMaxQueued) return;
        for (int64_t i = 0; i < n; ++i) w.q.emplace_back((int32_t) layer, ids[i]);
    }
    w.cv.notify_one();
}

bool FileExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (!complement_ready_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (index >= complement_offsets_.size() || complement_offsets_[index] == kNoComplement) return false;
    if (complement_offsets_[index] >= homes_start()) {
        const int r = detail::home_region_find(homes_, complement_offsets_[index], layer_blob_bytes_[(size_t) layer]);
        return r >= 0 && homes_[(size_t) r].pinned;
    }
    if (complement_offsets_[index] >= complement_bytes_) return top_pinned_;
    if (!complement_pinned_ || complement_host_ == nullptr) return false;
    // a partial pin (CS-T): only the registered prefix
    return !complement_partial_ ||
           complement_offsets_[index] + layer_blob_bytes_[(size_t) layer] <= complement_pin_limit_;
}

void FileExpertSource::repin_join() {
    for (auto& t : pin_threads_) t.join();
    pin_threads_.clear();
}

// Each range registered by itself: the whole arena (as loaded), or the ranges of an earlier WAKE.
void FileExpertSource::unregister_complement() {
    if (unpinned_ || complement_arena_ == nullptr) return;
    if (pin_units_.size() >= 2 && pin_state_) {
        for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
            if (pin_state_[i].load() == 1) (void) cudaHostUnregister((uint8_t*) complement_arena_ + pin_units_[i]);
    } else if (!complement_slice_at_.empty()) {
        for (uint64_t off : complement_slice_at_) (void) cudaHostUnregister((uint8_t*) complement_arena_ + off);
    } else {
        (void) cudaHostUnregister(complement_arena_);
    }
    (void) cudaGetLastError();
}

bool FileExpertSource::unpin_complement(std::string& err) {
    if (unpinned_) return true;
    if (!complement_ready_ || complement_arena_ == nullptr || !complement_partial_ ||
        complement_pin_limit_ != complement_bytes_ || complement_device_ == nullptr ||
        complement_device_ != complement_host_) {
        err = "the RAM copy is not one registered range read at its host addresses";
        return false;
    }
    for (size_t i = 0; i < complement_slice_at_.size(); ++i)
        if (complement_slice_dev_[i] != complement_host_ + complement_slice_at_[i]) {
            err = "the RAM copy is not registered at its host addresses";
            return false;
        }
    repin_join();
    unregister_complement();
    unpinned_ = true;
    pin_units_.clear();   // laid out again at the next WAKE (adaptive swaps may have moved blobs since)
    pin_state_.reset();
    return true;
}

void FileExpertSource::repin_start(int threads) {
    if (!unpinned_ || !pin_threads_.empty()) return;
    if (pin_units_.empty()) {
        // the ranges end where a blob starts on a page boundary, about 1 GiB apart (a blob never spans two ranges,
        // so every copy from one stays a copy from registered memory); the last one ends where the load registered
        constexpr uint64_t kPage = 4096, kUnit = 1ull << 30, kHuge = 2ull << 20;
        const uint64_t end = (complement_bytes_ + kHuge - 1) / kHuge * kHuge;
        std::vector<uint64_t> starts;
        for (uint64_t off : complement_offsets_)
            if (off != kNoComplement && off < complement_bytes_ && off % kPage == 0) starts.push_back(off);
        std::sort(starts.begin(), starts.end());
        pin_units_.push_back(0);
        for (uint64_t s : starts)
            if (s >= pin_units_.back() + kUnit) pin_units_.push_back(s);
        pin_units_.push_back(end);
    }
    const size_t n = pin_units_.size() - 1;
    pin_state_.reset(new std::atomic<int>[n]);
    for (size_t i = 0; i < n; ++i) pin_state_[i].store(0);
    pin_next_.store(0);
    for (int t = 0; t < std::max(1, threads); ++t)
        pin_threads_.emplace_back([this, n] {
            for (;;) {
                const size_t i = pin_next_.fetch_add(1);
                if (i >= n) return;
                const cudaError_t e = cudaHostRegister((uint8_t*) complement_arena_ + pin_units_[i],
                                                       (size_t) (pin_units_[i + 1] - pin_units_[i]),
                                                       cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (e != cudaSuccess) (void) cudaGetLastError();
                pin_state_[i].store(e == cudaSuccess ? 1 : 2, std::memory_order_release);
            }
        });
}

bool FileExpertSource::repin_wait(const void* p, uint64_t n) const {
    if (!unpinned_ || !pin_state_ || pin_units_.size() < 2) return true;
    const uint8_t* base = (const uint8_t*) complement_arena_;
    const uint8_t* q = (const uint8_t*) p;
    if (q < base || q >= base + pin_units_.back()) return true;   // not in the copy (a RAM home)
    const uint64_t lo = (uint64_t) (q - base), hi = std::min<uint64_t>(lo + n, pin_units_.back());
    size_t i = (size_t) (std::upper_bound(pin_units_.begin(), pin_units_.end(), lo) - pin_units_.begin()) - 1;
    for (; i + 1 < pin_units_.size() && pin_units_[i] < hi; ++i) {
        int s;
        while ((s = pin_state_[i].load(std::memory_order_acquire)) == 0) std::this_thread::yield();
        if (s != 1) return false;
    }
    return true;
}

bool FileExpertSource::repin_finish(std::string& err) {
    if (!unpinned_) return true;
    repin_join();
    if (!pin_state_) { err = "the RAM copy was not registered again"; return false; }
    for (size_t i = 0; i + 1 < pin_units_.size(); ++i)
        if (pin_state_[i].load() != 1) {
            err = "the driver refused to register the RAM copy again";
            return false;
        }
    unpinned_ = false;
    return true;
}

const uint8_t* FileExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (!pinned(layer, expert)) return nullptr;
    const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    const uint64_t off = complement_offsets_[index];
    if (off < complement_bytes_ && complement_device_ == nullptr) return nullptr;
    if (off >= homes_start()) {
        const int r = detail::home_region_find(homes_, off, layer_blob_bytes_[(size_t) layer]);
        return r >= 0 ? homes_[(size_t) r].device + (size_t) (off - homes_[(size_t) r].base) : nullptr;
    }
    if (off >= complement_bytes_) return top_device_ + (size_t) (off - complement_bytes_);
    return complement_slice_at_.empty() ? complement_device_ + (size_t) off :
        ram_pin_alias(complement_slice_at_, complement_slice_dev_, off);
}

bool FileExpertSource::pcie_layer(int64_t layer) const {
    if (complement_ready_ && complement_pinned_ && complement_device_ != nullptr)
        return layer >= 0 && layer < n_layers_;
    return device_alias(layer, 0) != nullptr;
}

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

// The fingerprint of the model's experts: the index and the layout in full, the experts sampled.
bool shared_arena_range_hash(const ExpertFiles& files, const basalt::kernels::cpu::ExpertLayout& lay, uint64_t& out,
                             std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "basalt-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);
    const std::pair<const char*, const FileRange*> small[] = {{"index", &files.index}, {"layout", &files.layout}};
    for (const auto& [name, r] : small) {
        hash_text(h, name);
        std::vector<uint8_t> raw;
        std::string e;
        if (r->empty() || !read_range(*r, raw, e)) { hash_u64(h, 0); continue; }
        hash_u64(h, 1);
        h = fnv1a64(raw.data(), (uint64_t) raw.size(), h);
    }
    const uint64_t bytes = files.experts.size();
    hash_text(h, "experts");
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        if (!read_range_at(files.experts, at, buf.data(), buf.size(), err)) {
            err = "ArenaExpertSource: cannot sample the experts: " + err;
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

ArenaExpertSource::~ArenaExpertSource() { close(); }

// EXL3 (expert layout v8, tools/exl3_pack.py): the arena from the checkpoint's safetensors files, read in place.
// Each expert's region is pread as one span - its roles are contiguous there - and its three roles placed one
// after another, the blob the layout describes.  The caller checked the index (expert_layout_load_index opened
// the files and verified their sizes).
bool load_experts_extents(uint8_t* dst, const basalt::kernels::cpu::ExpertLayout& lay, int threads, std::string& err) {
    if (lay.ext_off.size() != (size_t) (lay.n_layers * lay.n_expert)) {   // the expert_layout_load_index guard
        err = "the EXL3 expert regions are not loaded (the pack's experts.idx)";
        return false;
    }
    std::vector<int> fds;
    for (const auto& p : lay.ext_paths) {
        const int fd = basalt::platform::open_fd_utf8(p);
        if (fd < 0) {
            err = "cannot open " + p;
            for (int f : fds) basalt::platform::close_fd(f);
            return false;
        }
        fds.push_back(fd);
    }
    std::atomic<int64_t> next{0};
    std::atomic<bool> bad{false};
    auto worker = [&] {
        std::vector<uint8_t> buf;
        for (;;) {
            const int64_t l = next.fetch_add(1);
            if (l >= lay.n_layers || bad) break;
            uint64_t lo = ~0ull, hi = 0;
            for (int r = 0; r < 3; ++r) {
                lo = std::min(lo, lay.role_at[(size_t) (3 * l + r)]);
                hi = std::max(hi, lay.role_at[(size_t) (3 * l + r)] + lay.role_n[(size_t) (3 * l + r)]);
            }
            buf.resize((size_t) (hi - lo));
            for (int64_t e = 0; e < lay.n_expert && !bad; ++e) {
                const size_t k = (size_t) (l * lay.n_expert + e);
                if (!basalt::platform::pread_all(fds[(size_t) lay.ext_file[k]], buf.data(), buf.size(),
                                                 lay.ext_off[k] + lo)) {
                    bad = true;
                    break;
                }
                uint8_t* b = dst + (size_t) lay.blob_offset(l, e);
                uint64_t at = 0;
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * l + r);
                    std::memcpy(b + at, buf.data() + (lay.role_at[i] - lo), (size_t) lay.role_n[i]);
                    at += lay.role_n[i];
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < std::max(1, threads); ++i) th.emplace_back(worker);
    for (auto& t : th) t.join();
    for (int f : fds) basalt::platform::close_fd(f);
    if (bad) err = "a short read of an EXL3 expert region";
    return !bad;
}

bool ArenaExpertSource::open(const ExpertFiles& files_in, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err,
                             const std::string& shared_arena_file) {
    close();
    const std::string& path = files_in.experts.path;
    // the layout (the per-layer blobs) was loaded by the driver
    const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong file should name the two numbers rather than spend a
    // minute of loading first.
    const bool from_ext = lay.extents() && !files_in.experts.exists();   // EXL3 v8: the regions are read in place
    if (!from_ext) {
        if (!files_in.experts.exists()) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = files_in.experts.size();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: a file padded for whole-slot copies
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the model this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // THE RAM BEFORE THE ALLOCATION.  The arena is an anonymous mapping that succeeds whatever the host has;
    // its pages are committed as the load writes them, so a container whose memory limit is below the arena would be
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is certain
    // to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an engine
    // still exiting) is refused as well, with the numbers: the arena is locked resident, so the room is needed up front.
    ram_warning_.clear();
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (basalt::platform::HostMemory hm; shared_arena_file.empty() && basalt::platform::host_available_memory(hm)) {
        const uint64_t need = want + (uint64_t) blob;
        const double gib = 1073741824.0;
        char buf[512];
        if (hm.cgroup_limit < need) {
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        // the arena is locked resident: it must leave the reserve free, or the machine swaps
        bool known = false;
        const uint64_t budget = platform::ram_budget(&known);
        if ((known && need > budget) || hm.available < need) {
            std::snprintf(buf, sizeof buf,
                          "the experts need %.1f GiB of RAM, %.1f GiB is available; use --resident-experts or "
                          "--mmap-experts", (double) need / gib, (double) hm.available / gib);
            err = buf;
            return false;
        }
    }

    uint64_t arena_hash = 0;
    if (!shared_arena_file.empty() && !shared_arena_range_hash(files_in, lay, arena_hash, err)) return false;

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.blob_bytes(l) * (uint64_t) n_expert);
    }
    bounds.push_back(want);
    PinnedArena* a = new PinnedArena(want + (uint64_t) blob, bounds, shared_arena_file,
                                     arena_hash);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(want + (uint64_t) blob) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    // read through the file cache, which a warm restart serves from.  EXL3 in place: the regions sit in as many
    // safetensors files as the pack has shards and a LoadPlan item takes one fd, so they are read layer by layer.
    std::string read_err;
    const auto arena_t0 = std::chrono::steady_clock::now();
    bool read_ok = false;
    if (from_ext) {
        read_ok = load_experts_extents(a->data(), lay, std::max(threads, 1), read_err);
    } else {
        const int fd = basalt::platform::open_fd_utf8(path);
        if (fd < 0) {
            delete a;
            err = "ArenaExpertSource: cannot open " + path;
            return false;
        }
        LoadPlan arena_plan;
        const int arena_file = arena_plan.file_fd(fd);
        for (size_t l = 0; l < (size_t) n_layers; ++l) {
            LoadItem it;
            it.file = arena_file;
            it.off = files_in.experts.offset + loff[l];
            it.bytes = lbytes[l];
            it.host = a->data() + (size_t) loff[l];
            arena_plan.add(it);
        }
        Loader arena_loader(std::max(threads, 1));
        read_ok = arena_loader.run(arena_plan, read_err);
        basalt::platform::close_fd(fd);
    }
    const double arena_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - arena_t0).count();
    if (!read_ok) {
        delete a;
        err = "ArenaExpertSource: the expert load was refused: " + read_err;
        return false;
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    if (a->registered_bytes > 0) {
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = a->note;
    gib_per_s_ = arena_s > 0 ? (double) want / 1073741824.0 / arena_s : 0.0;
    return true;
}

void ArenaExpertSource::close() {
    map_.reset();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
    if (!map_ || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    map_.prefetch(lay.blob_offset(layer, expert), lay.blob_bytes(layer));
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays (see
// MappedFile::release).
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
    if (!map_ || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    return map_.release(lay.blob_offset(layer, expert), lay.blob_bytes(layer));
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    return lay.blob_offset(layer, expert) + lay.blob_bytes(layer) <= pinned_bytes_;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (uint64_t) expert * lay.blob_bytes(layer);
}

const uint8_t* ArenaExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_ || layer * n_expert_ + expert >= blobs_)
        return nullptr;
    return base_ + basalt::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    ++reads_;
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + basalt::kernels::cpu::expert_layout().blob_offset(layer, expert);
}

}  // namespace basalt::core
