// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/expert_readers.hpp"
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


// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::FileExpertSource() = default;

FileExpertSource::~FileExpertSource() { cache_.stop_ahead(); role_readers_.reset(); advise_worker_.reset(); close(); }

bool FileExpertSource::open(const FileRange& experts, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (!map_.open(experts, n_layers, n_expert, cache_.wanted() > 0, err)) { close(); return false; }
    // the application cache: an EXL3 pack's blobs are always read as pieces, a mapped pack's when the cache is asked for
    if (map_.in_place() || (cache_.wanted() > 0 && map_.fd() >= 0)) {
        stage_.hold(map_.largest_blob());   // a staging slot holds any blob
        cache_.init(map_, stage_.blob_bytes());
    }
    return true;
}

void FileExpertSource::close() {
    cache_.stop_ahead();   // its reads land in the cache's slots
    ahead_slot_.clear();
    if (role_readers_) role_readers_->finish();
    stage_.close();
    cache_.close();
    ram_.close();
    file_reads_.store(0);
    ram_reads_.store(0);
    file_read_bytes_.store(0);
    file_us_.store(0);
    map_.close();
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



// A layer-major prompt's rows: the segment's slots leave the LRU (no claim finds them) once no read lands in them, and
// come back empty at the oldest end.
void* FileExpertSource::lend(uint64_t bytes) {
    if (!cache_.lend_ready(bytes)) return nullptr;
    if (role_readers_) role_readers_->finish();
    return cache_.lend(bytes);
}

bool FileExpertSource::in_ram(int64_t layer, int64_t expert) {
    if (resident_blob(layer, expert) != nullptr) return true;
    if (!cache_.on()) return false;
    std::lock_guard<std::recursive_mutex> dl(cache_.mutex());
    return cache_.find(layer * map_.n_expert() + expert) >= 0;
}

void FileExpertSource::return_lent() { cache_.return_lent(); }






int FileExpertSource::file_pieces(int64_t layer, int64_t expert, FilePiece (&out)[3]) const {
    // a mapped pack too once its blobs are read as pieces (the cache): a blob() of one would read it on the caller's
    // thread into the cache, where the mapping's pointer cost nothing
    if (!reads_pieces()) return 0;
    // a blob held in RAM is not read from the files
    if (ram_.complement_ready() && layer >= 0 && expert >= 0 && layer < map_.n_layers() && expert < map_.n_expert()) {
        const size_t index = (size_t) layer * (size_t) map_.n_expert() + (size_t) expert;
        if (ram_.held(index)) return 0;
    }
    const int np = map_.pieces(layer, expert, out);
    if (np == 3 && !map_.in_place()) {   // a mapped pack's thirds lie one after another: one range
        out[0].bytes += out[1].bytes + out[2].bytes;
        return 1;
    }
    return np;
}




const uint8_t* FileExpertSource::staged_blob(int64_t layer, int64_t expert) {
    if (role_readers_) role_readers_->finish();   // a slot of the last batch is whole when blob() returns it
    const int64_t key = layer * map_.n_expert() + expert;
    std::unique_lock<std::recursive_mutex> dl(cache_.mutex(), std::defer_lock);
    if (cache_.on()) {   // the application cache holds it: no read
        dl.lock();
        if (const int h = cache_.find(key); h >= 0) {
            ++cache_.stats.blob_hits;
            if (AheadReaders* a = cache_.ahead()) a->wait(h);
            return cache_.slot(h).data;
        }
        ++cache_.stats.blob_reads;
    }
    bool fill = false;
    StageSlot* s = stage_.claim(layer, key, fill);
    if (s == nullptr) return nullptr;
    if (fill) {
        FilePiece dp[3];
        if (cache_.on() && map_.pieces(layer, expert, dp) == 3 && direct_span(dp)) {
            // one unbuffered read of the span, the roles copied into blob order (no mapped pages, no OS file cache)
            if (!read_file_pieces(dp, 3, s->data)) {
                stage_.forget(s);
                return nullptr;
            }
        } else if (!map_.copy_from_files(layer, expert, s->data)) {
            stage_.forget(s);
            return nullptr;
        }
        file_read_bytes_.fetch_add(map_.layer_blob_bytes()[(size_t) layer], std::memory_order_relaxed);
    }
    return s->data;
}

bool FileExpertSource::layer_blobs_start(int64_t layer, const int32_t* experts, int n, const uint8_t** out,
                                         bool* pending) {
    std::lock_guard<std::recursive_mutex> dl(cache_.mutex());
    if (role_readers_) role_readers_->finish();   // the last batch's slots may be reused below
    if (!reads_pieces() || layer < 0 || layer >= map_.n_layers())
        return ExpertSource::layer_blobs_start(layer, experts, n, out, pending);
    if (!role_readers_) {
        role_readers_.reset(new RoleReaders(kRoleReaders));
        role_readers_->busy = &demand_busy_;
    }
    auto& batch = role_readers_->batch;
    role_readers_->left_of.assign((size_t) n, 0);
    ahead_slot_.assign((size_t) n, -1);
    AheadReaders* ahead = cache_.ahead();
    if (ahead) cache_.ahead_cancel(layer, experts, n, map_.n_expert());
    AppCacheStats& st = cache_.stats;
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        out[i] = nullptr;
        pending[i] = false;
        const int64_t e = experts[i];
        if (e < 0 || e >= map_.n_expert()) {
            ok = false;
            continue;
        }
        if (const uint8_t* r = resident_blob(layer, e)) {   // RAM: no read

            if (ram_.in_copy((size_t) layer * (size_t) map_.n_expert() + (size_t) e))
                ram_reads_.fetch_add(1, std::memory_order_relaxed);
            out[i] = r;
            ++reads_;
            continue;
        }
        const int64_t key = layer * map_.n_expert() + e;
        bool fill = false;
        StageSlot* s = cache_.on() ? cache_.claim(layer, key, fill) : stage_.claim(layer, key, fill);
        FilePiece p[3];
        if (s != nullptr && fill && map_.pieces(layer, e, p) != 3) {
            if (cache_.on()) cache_.forget(s);
            else stage_.forget(s);
            s = nullptr;
        }
        if (s == nullptr) {
            ok = false;
            continue;
        }
        if (!fill && cache_.on()) {   // in the cache: maybe read ahead, maybe still being read
            const int si = cache_.slot_of(s);
            if (s->ahead) {
                s->ahead = false;
                ++st.ahead_used;
            }
            if (ahead && !ahead->ready(si)) {
                ahead_slot_[(size_t) i] = si;
                pending[i] = true;
                ++st.ahead_late;
                ahead->promote(si);
            }
        }
        if (fill && cache_.on() && direct_span(p)) {
            // one aligned span of the file holds the three roles: read it unbuffered in kDirectChunks parts side by
            // side, each part scattered into the blob's role order
            const ChunkPlan c = chunks_of(p, kDirectChunks);
            int nchunk = 0;
            for (uint64_t a = c.alo; a < c.ahi; a += c.per) {
                RoleReaders::Task t;
                t.p = p[0];
                t.dst = s->data;
                t.blob = i;
                t.chunk = true;
                t.ca = a;
                t.cb = std::min(c.ahi, a + c.per);
                t.pc[0] = p[0], t.pc[1] = p[1], t.pc[2] = p[2];
                batch.push_back(t);
                ++nchunk;
            }
            role_readers_->left_of[(size_t) i] = nchunk;
            pending[i] = true;
            file_read_bytes_.fetch_add(map_.layer_blob_bytes()[(size_t) layer], std::memory_order_relaxed);
        } else if (fill) {
            for (const FilePiece& x : p) batch.push_back({x, s->data, i});
            role_readers_->left_of[(size_t) i] = 3;
            pending[i] = true;
            file_read_bytes_.fetch_add(map_.layer_blob_bytes()[(size_t) layer], std::memory_order_relaxed);
        }
        if (ram_.complement_ready()) file_reads_.fetch_add(1, std::memory_order_relaxed);
        ++reads_;
        out[i] = s->data;
    }
    role_readers_->start();
    if (cache_.on() && st.hits + st.misses > 0 && (st.hits + st.misses) / 9600 != (st.hits + st.misses - (uint64_t) n) / 9600) {
        double f_ms = 0, f_max = 0, q_ms = 0, r_ms = 0;
        uint64_t f_n = 0, t_n = 0;
        role_readers_->take_fill_stats(f_ms, f_max, q_ms, r_ms, f_n, t_n);
        basalt::log::info("basalt", "application cache: %llu hits, %llu misses (%.1f%% hit); GPU-cache fills: %llu from it, %llu read; chunks %llu ok, %llu short; fills %.2f ms issue->ready (max %.2f, %llu), queue %.2f + read %.2f ms/task (%llu)", (unsigned long long) st.hits,
                          (unsigned long long) st.misses, 100.0 * (double) st.hits / (double) (st.hits + st.misses),
                          (unsigned long long) st.blob_hits, (unsigned long long) st.blob_reads,
                          (unsigned long long) RoleReaders::chunks_ok.load(), (unsigned long long) RoleReaders::chunks_fallback.load(),
                          f_ms, f_max, (unsigned long long) f_n, q_ms, r_ms, (unsigned long long) t_n);
        if (st.ahead_issued > 0)
            basalt::log::info("basalt", "read-ahead: %llu blobs read ahead, %llu asked for (%llu of them still being read), "
                              "%llu dropped unread, %llu evicted unused, %llu promoted", (unsigned long long) st.ahead_issued,
                              (unsigned long long) st.ahead_used, (unsigned long long) st.ahead_late,
                              (unsigned long long) st.ahead_cancelled, (unsigned long long) st.ahead_unused,
                              (unsigned long long) cache_.ahead()->promoted);
    }
    return ok;
}


void FileExpertSource::read_ahead(int64_t layer, const int32_t* experts, int n) {
    if (!cache_.on() || !reads_pieces() || layer < 0 || layer >= map_.n_layers() || n <= 0) return;
    std::lock_guard<std::recursive_mutex> dl(cache_.mutex());
    AheadReaders& ahead = cache_.ahead_start(&demand_busy_);
    std::vector<AheadReaders::Item> items;
    for (int i = 0; i < n; ++i) {
        const int64_t e = experts[i];
        if (e < 0 || e >= map_.n_expert() || resident_blob(layer, e) != nullptr) continue;
        const int64_t key = layer * map_.n_expert() + e;
        if (cache_.find(key) >= 0) continue;   // cached or being read
        bool fill = false;
        StageSlot* s = cache_.claim(layer, key, fill, false);
        if (s == nullptr || !fill) continue;
        FilePiece p[3];
        if (map_.pieces(layer, e, p) != 3 || !direct_span(p)) {
            cache_.forget(s);
            continue;
        }
        const int si = cache_.slot_of(s);
        const ChunkPlan c = chunks_near(p, kAheadChunk);
        int nchunk = 0;
        for (uint64_t a = c.alo; a < c.ahi; a += c.per) {
            AheadReaders::Item it;
            it.layer = layer;
            it.t.p = p[0];
            it.t.dst = s->data;
            it.t.chunk = true;
            it.t.ca = a;
            it.t.cb = std::min(c.ahi, a + c.per);
            it.t.pc[0] = p[0], it.t.pc[1] = p[1], it.t.pc[2] = p[2];
            it.slot = si;
            items.push_back(it);
            ++nchunk;
        }
        cache_.ahead_issue(si, nchunk);
        file_read_bytes_.fetch_add(map_.layer_blob_bytes()[(size_t) layer], std::memory_order_relaxed);
    }
    ahead.push(items);
}

void FileExpertSource::blob_wait(int i) {
    if (i >= 0 && (size_t) i < ahead_slot_.size() && ahead_slot_[(size_t) i] >= 0) {
        cache_.ahead()->wait(ahead_slot_[(size_t) i]);
        return;
    }
    if (role_readers_) role_readers_->wait(i);
}

bool FileExpertSource::blob_ready(int i) {
    if (i >= 0 && (size_t) i < ahead_slot_.size() && ahead_slot_[(size_t) i] >= 0) return cache_.ahead()->ready(ahead_slot_[(size_t) i]);
    return !role_readers_ || role_readers_->ready(i);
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
    if (!map_.readable()) return false;
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= map_.n_layers() || e >= map_.n_expert()) continue;
        // an expert held in RAM is not read from the file
        if (ram_.complement_ready() && ram_.in_copy((size_t) l * (size_t) map_.n_expert() + (size_t) e))
            continue;
        if (const uint8_t* b = map_.mapped_blob(l, e)) basalt::platform::advise_willneed(b, map_.layer_blob_bytes()[(size_t) l]);
        else   // EXL3: the blob's three ranges, in the files that hold them
            for (int r = 0; r < 3; ++r)
                if (uint64_t bytes = 0; const uint8_t* p = map_.ext_role(l, e, r, bytes))
                    basalt::platform::advise_willneed(p, bytes);
    }
    return true;
}

uint64_t FileExpertSource::expert_bytes() const { return map_.expert_bytes(); }

bool FileExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    if (!map_.readable() || dst == nullptr || layer < 0 || expert < 0 ||
        layer >= map_.n_layers() || expert >= map_.n_expert())
        return false;
    const size_t index = (size_t) layer * (size_t) map_.n_expert() + (size_t) expert;
    const uint64_t bytes = map_.layer_blob_bytes()[(size_t) layer];
    if (ram_.complement_ready()) {
        const uint8_t* held = ram_.copy_at(index, bytes);
        if (held == nullptr) held = ram_.staged_at(index);
        if (held != nullptr) {
            std::memcpy(dst, held, (size_t) bytes);
            return true;
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!map_.copy_from_files(layer, expert, dst)) return false;
    file_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                       std::memory_order_relaxed);
    file_read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

bool FileExpertSource::file_extent(int64_t layer, int64_t expert, int& fd, uint64_t& offset) const {
    const uint8_t* b = map_.mapped_blob(layer, expert);
    if (b == nullptr || map_.fd() < 0) return false;
    const size_t index = (size_t) layer * (size_t) map_.n_expert() + (size_t) expert;
    // a blob held in RAM (the complement, or a staged exchange) is not read from the file
    if (ram_.complement_ready() && ram_.held(index))
        return false;
    fd = map_.fd();
    offset = map_.file_off() + (uint64_t) (b - map_.base());
    return true;
}
























uint64_t FileExpertSource::rerank_swap(int64_t layer, int64_t in, int64_t out) {
    if (!ram_.complement_ready() || !cache_.on() || layer < 0 || layer >= map_.n_layers() || in < 0 || out < 0 ||
        in >= map_.n_expert() || out >= map_.n_expert() || in == out)
        return 0;
    if (!ram_.can_take(layer, in, out)) return 0;
    std::lock_guard<std::recursive_mutex> dl(cache_.mutex());
    const int sl = cache_.find(layer * map_.n_expert() + in);
    if (sl < 0) return 0;
    StageSlot& v = cache_.slot(sl);
    if (v.ahead || cache_.being_read(sl)) return 0;
    const uint64_t bytes = ram_.take_place(layer, in, out, v.data);
    if (bytes == 0) return 0;
    cache_.drop_to_oldest(sl);
    return bytes;
}

bool FileExpertSource::equals_file(int64_t layer, int64_t expert, const uint8_t* bytes) const {
    if (bytes == nullptr || layer < 0 || layer >= map_.n_layers()) return false;
    std::vector<uint8_t> f((size_t) map_.layer_blob_bytes()[(size_t) layer]);
    return map_.copy_from_files(layer, expert, f.data()) && std::memcmp(f.data(), bytes, f.size()) == 0;
}






const uint8_t* FileExpertSource::blob(int64_t layer, int64_t expert) {
    if (!map_.readable() || layer < 0 || expert < 0 || layer >= map_.n_layers() || expert >= map_.n_expert()) return nullptr;
    const size_t index = (size_t) layer * (size_t) map_.n_expert() + (size_t) expert;
    const uint8_t* result = nullptr;
    bool from_files = true;
    if (ram_.complement_ready()) {
        result = ram_.copy_at(index, map_.layer_blob_bytes()[(size_t) layer]);
        if (result != nullptr) {
            ram_reads_.fetch_add(1, std::memory_order_relaxed);
            from_files = false;
        } else if (const uint8_t* staged = ram_.staged_at(index)) {
            result = staged;
            from_files = false;
        }
    }
    if (from_files) {
        if (reads_pieces()) {
            result = staged_blob(layer, expert);   // the cache's slot, or the pieces read into a staging slot
            if (ram_.complement_ready() && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
        } else {
            result = map_.mapped_blob(layer, expert);
            if (result != nullptr)
                file_read_bytes_.fetch_add(map_.layer_blob_bytes()[(size_t) layer], std::memory_order_relaxed);
            if (ram_.complement_ready() && result != nullptr) file_reads_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (result != nullptr) ++reads_;
    return result;
}


// The RAM copy, else an application-cache slot that holds the blob whole; the map is the host thread's, so a lookup
// it holds the lock for is skipped.
const uint8_t* FileExpertSource::warm_blob(int64_t layer, int64_t expert) {
    if (const uint8_t* r = resident_blob(layer, expert)) return r;
    if (!cache_.on() || layer < 0 || expert < 0 || layer >= map_.n_layers() || expert >= map_.n_expert()) return nullptr;
    std::unique_lock<std::recursive_mutex> dl(cache_.mutex(), std::try_to_lock);
    if (!dl.owns_lock()) return nullptr;
    const int h = cache_.find(layer * map_.n_expert() + expert);
    if (h < 0) return nullptr;
    if (cache_.being_read(h)) return nullptr;   // still read
    return cache_.slot(h).data;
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
    if (!map_.readable() || ids == nullptr || n <= 0) return;
    if (cache_.on()) return;   // no OS file cache to warm
    std::call_once(advise_once_, [this] { advise_worker_.reset(new AdviseWorker(this)); });
    AdviseWorker& w = *advise_worker_;
    {
        std::lock_guard<std::mutex> g(w.mu);
        if (w.q.size() + (size_t) n > AdviseWorker::kMaxQueued) return;
        for (int64_t i = 0; i < n; ++i) w.q.emplace_back((int32_t) layer, ids[i]);
    }
    w.cv.notify_one();
}










}  // namespace basalt::core
