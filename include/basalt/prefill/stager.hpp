// include/basalt/prefill/stager.hpp - the prompt path's host copies of the experts the arena did not pin.
//
// The experts the arena could not pin are copied into pinned buffers by these threads, ahead of the launches. Copied
// in line by the launching thread they would leave the GPU without queued work while each memcpy runs. Job j - a
// layer's j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of
// job j - kRing (recorded by the launching thread, `issued`) is done.
//
// A pack places its expert blobs on a 256-byte grid, while an unbuffered read wants its file offset and its length on
// the device's block grid. A file-backed job therefore reads the aligned span that holds its blob and keeps the blob
// at that span's shift; wait() hands the caller the blob, not the span's start.
#pragma once

#include "basalt/core/expert_source.hpp"
#include "basalt/core/expert_readers.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/direct_fd_cache.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::prefill {

struct Stager {
    // the pinned ring's depth: how far the host copies can run ahead of the DMAs of the unpinned experts' blobs
    int kRing = 32;
    // how many jobs ahead of the one being copied the OS is asked to read from the file
    static constexpr size_t kAhead = 64;
    // a job whose bytes are only in the model file (fd >= 0) is read into the buffer with pread at `off`; the others
    // are copied from `src`. An EXL3 blob is `np` ranges of the checkpoint files (`parts`), read as one span into its
    // place of the buffer: the job then keeps no pointer into the source's staging slots, so it can wait for its turn.
    // `entry` keeps a stable indirection to the current direct-or-buffered descriptor.
    struct Job {
        const uint8_t* src;
        size_t bytes;
        int fd = -1;
        uint64_t off = 0;
        int np = 0;
        core::FilePiece parts[3];
        DirectFdCache::Entry* entry = nullptr;
    };
    // reader threads for the file-backed jobs: each blocks in its read, so the threads are the reads in flight
    static constexpr int kIoThreads = 16;
    // An unbuffered read's offset and length must sit on the device's block grid. 4 KiB covers a 512e and a 4Kn drive
    // without asking the volume, and every buffer is allocated with kSpanPad so a blob fits after its span's shift.
    static constexpr size_t kDirectAlign = 4096;
    static constexpr size_t kSpanPad = 2 * kDirectAlign;
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    std::atomic<bool> abort{false};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = -1;
    DirectFdCache direct;

    bool init(size_t blob_bytes, int nthreads) {
        cudaGetDevice(&device);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = cudaHostAlloc((void**) &buf[i], blob_bytes + kSpanPad, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes + kSpanPad);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
        }
        for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        const core::OnDevice od(device);
        for (size_t i = 0; i < dma_done.size(); ++i)
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
        for (size_t i = 0; i < buf.size(); ++i)
            if (buf[i] && i < pinned.size() && pinned[i]) cudaFreeHost(buf[i]);
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing)   // job j - kRing's DMA from this buffer is queued
                    while (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing)
                        std::this_thread::yield();
                if (abort.load(std::memory_order_acquire)) {
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                // was a ring entry the routing skipped (an event never recorded returns at once)
                cudaEventSynchronize(dma_done[b]);
                const Job& jb = jobs[(size_t) j];
                if (jb.np > 0) {   // an EXL3 blob: its roles, read as one span of the file (the mapping when that fails)
                    core::read_file_pieces(jb.parts, jb.np, buf[b]);
                } else if (jb.fd >= 0) {
                    int fd = direct.read_fd(jb.entry, jb.fd);
                    // A pageable buffer is not on the direct read's grid: only the file cache can fill it.
                    if (((std::uintptr_t) buf[b] & (kDirectAlign - 1)) != 0) fd = jb.fd;
                    if (!read_file(jb, fd, buf[b])) {
                        direct.mark_failed(jb.entry, fd);                // redirects unclaimed jobs in this batch
                        std::memcpy(buf[b] + direct_shift(jb), jb.src, jb.bytes);   // the mapping as the fallback
                    }
                } else {
                    const size_t a = (size_t) j + kAhead;
                    if (a < jobs.size() && jobs[a].fd < 0 && jobs[a].np == 0)
                        basalt::platform::advise_willneed(jobs[a].src, jobs[a].bytes);
                    std::memcpy(buf[b], jb.src, jb.bytes);
                }
                ready[(size_t) j].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    /// Where the blob sits in its aligned span; 0 for the jobs that are not read from the model file.
    static size_t direct_shift(const Job& jb) {
        return jb.np == 0 && jb.fd >= 0 ? (size_t) (jb.off & (kDirectAlign - 1)) : 0;
    }
    static bool read_file(const Job& jb, int fd, uint8_t* dst) {
        // The span starts at the aligned offset below the blob and covers the blob's bytes plus its shift, rounded up
        // to the grid. Its tail can run past EOF by that rounding: a short read is complete once the blob's own bytes
        // are in. A direct read through a 256-grid blob would otherwise fail with EINVAL and demote the file.
        const size_t shift = direct_shift(jb);
        const uint64_t off = jb.off - shift;
        const size_t want = (shift + jb.bytes + kDirectAlign - 1) & ~(kDirectAlign - 1);
        size_t done = 0;
        while (done < want) {
            const int64_t n = basalt::platform::pread(fd, dst + done, want - done, off + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return done >= shift + jb.bytes;
            done += (size_t) n;
            if (done >= shift + jb.bytes) return true;
        }
        return true;
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        bool any_file = false;
        // The same pack fd commonly backs many experts in a layer. Revalidate it once per batch, not once per job;
        // the previous layer is finished before start(), so a descriptor reuse at a batch boundary is still caught.
        std::unordered_map<int, DirectFdCache::Entry*> entries_this_batch;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (jobs[i].np > 0) {
                any_file = true;
            } else if (jobs[i].fd >= 0) {
                auto [it, inserted] = entries_this_batch.emplace(jobs[i].fd, nullptr);
                if (inserted) it->second = direct.get(jobs[i].fd);
                jobs[i].entry = it->second;
                any_file = true;
            } else if (i < kAhead) {
                basalt::platform::advise_willneed(jobs[i].src, jobs[i].bytes);
            }
        }
        while (any_file && (int) threads.size() < kIoThreads) threads.emplace_back([this] { work(); });
        abort.store(false, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return buf[j % kRing] + direct_shift(jobs[(size_t) j]);
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, cudaStream_t copy) {
        cudaEventRecord(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        abort.store(true, std::memory_order_release);
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

/// A stager job for the expert's blob `b`: read from the model file when that is where it lives.
inline Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes) {
    Stager::Job j;
    j.src = b;
    j.bytes = bytes;
    int fd = -1;
    uint64_t off = 0;
    if (src.file_extent(l, e, fd, off)) {
        j.fd = fd;
        j.off = off;
    }
    return j;
}

/// A stager job for an expert the file holds in pieces (EXL3): the stager reads its roles itself, so no blob() call is
/// needed. False, and no job, for any other expert.
inline bool make_piece_job(core::ExpertSource& src, int64_t l, int32_t e, Stager::Job& j) {
    const int np = src.file_pieces(l, e, j.parts);
    if (np <= 0) return false;
    j.np = np;
    j.bytes = 0;
    for (int p = 0; p < np; ++p) j.bytes += j.parts[p].bytes;
    return true;
}

}  // namespace basalt::prefill
