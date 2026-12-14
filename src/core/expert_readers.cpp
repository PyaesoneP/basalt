// src/core/expert_readers.cpp - the threads that read the experts from their files (see the header).
#include "basalt/core/expert_readers.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace basalt::core {

void demote_direct(const FilePiece& p, const char* why) {
    if (p.direct < 0 || p.direct_live == nullptr) return;
    int expected = p.direct;
    if (p.direct_live->compare_exchange_strong(expected, -1))
        basalt::log::warn("basalt", "EXL3 direct read failed (%s): descriptor %d reads buffered from now on", why, p.direct);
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

RoleReaders::ChunkBuf::~ChunkBuf() { basalt::platform::free_aligned(data); }

void RoleReaders::take_fill_stats(double& fill_ms, double& fill_max_ms, double& claim_ms, double& read_ms, uint64_t& fills,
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

void RoleReaders::read_roles(const FilePiece* pc, int n, uint8_t* dst) {
    for (int i = 0; i < n; ++i) {
        const FilePiece& x = pc[i];
        if (!basalt::platform::pread_all(x.fd, dst + x.dst, x.bytes, x.offset))
            std::memcpy(dst + x.dst, x.mapped, (size_t) x.bytes);   // the mapping, when the read fails
    }
}

void RoleReaders::read_chunk(const Task& t) {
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

RoleReaders::RoleReaders(int n) {
    for (int i = 0; i < n; ++i) threads.emplace_back([this] { work(); });
}

RoleReaders::~RoleReaders() {
    finish();
    {
        std::lock_guard<std::mutex> g(mu);
        quit = true;
    }
    cv.notify_all();
    for (auto& t : threads) t.join();
}

void RoleReaders::read(const Task& t) {
    if (t.chunk) { read_chunk(t); return; }
    read_roles(&t.p, 1, t.dst);
}

void RoleReaders::work() {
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

void RoleReaders::start() {
    std::lock_guard<std::mutex> g(mu);
    next = 0;
    left = batch.size();
    if (busy != nullptr) busy->fetch_add((int) left, std::memory_order_acq_rel);
    live = true;
    t0 = Clock::now();
    cv.notify_all();
}

void RoleReaders::wait(int i) {
    std::unique_lock<std::mutex> lk(mu);
    if (i >= 0 && (size_t) i < left_of.size()) done_cv.wait(lk, [&] { return left_of[(size_t) i] == 0; });
}

bool RoleReaders::ready(int i) {
    std::lock_guard<std::mutex> g(mu);
    return i < 0 || (size_t) i >= left_of.size() || left_of[(size_t) i] == 0;
}

void RoleReaders::finish() {
    std::unique_lock<std::mutex> lk(mu);
    done_cv.wait(lk, [&] { return left == 0; });
    live = false;
    batch.clear();
    left_of.clear();
    next = 0;
}

AheadReaders::AheadReaders(int n, std::atomic<int>* l, size_t slots, const std::atomic<int>* b, int cb, int ci)
    : left(l), started(slots, 0), busy(b), cap_busy(cb), cap_idle(ci) {
    for (int i = 0; i < n; ++i) threads.emplace_back([this] { work(); });
}

AheadReaders::~AheadReaders() {
    {
        std::lock_guard<std::mutex> g(mu);
        quit = true;
        for (const Item& it : q) left[it.slot].store(0, std::memory_order_release);
        q.clear();
    }
    cv.notify_all();
    for (auto& t : threads) t.join();
}

bool AheadReaders::may_start() const {
    if (q.empty()) return false;
    if (q.front().urgent) return true;
    return inflight < (busy->load(std::memory_order_acquire) > 0 ? cap_busy : cap_idle);
}

void AheadReaders::work() {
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

void AheadReaders::push(const std::vector<Item>& items) {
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

void AheadReaders::promote(int slot) {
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

void AheadReaders::wait(int slot) {
    if (left[slot].load(std::memory_order_acquire) == 0) return;
    std::unique_lock<std::mutex> lk(mu);
    done_cv.wait(lk, [&] { return left[slot].load(std::memory_order_acquire) == 0; });
}

}  // namespace basalt::core
