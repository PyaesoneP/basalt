// include/basalt/prefill/direct_fd_cache.hpp - unbuffered handles for the files a prompt path reads experts from.
//
// The stager reads expert blobs through descriptors the expert source holds. A second handle on the same file,
// opened without the page cache, keeps whole blobs in flight instead of the file cache's readahead. A file system that
// refuses the flag keeps the buffered descriptor.
//
// Entries are keyed by the descriptor number the source holds, and a number comes back around when its file closes: an
// entry is only good while the number names the file the entry was opened for, so a hit checks that identity. Workers
// load an entry's active descriptor immediately before a read. A failed direct read therefore redirects work not yet
// reading in this batch to the buffered descriptor, while the failed descriptor remains open until no worker can hold it.
#pragma once

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace basalt::prefill {

class DirectFdCache {
public:
    struct Entry {
        int fd;
        uint64_t dev, ino;
        std::atomic<int> active_fd;
        // Both are guarded by DirectFdCache::mu. `unbuffered` says active_fd is owned by the cache rather than the
        // borrowed source fd; once a direct read fails it moves to retired before active_fd switches back.
        bool unbuffered = false;
        bool degraded = false;

        Entry(int source_fd, int read_fd, uint64_t source_dev, uint64_t source_ino, bool is_unbuffered)
            : fd(source_fd), dev(source_dev), ino(source_ino), active_fd(read_fd), unbuffered(is_unbuffered) {}
    };

    Entry* get(int fd) {
        if (fd < 0) return nullptr;
        uint64_t dev = 0, ino = 0;
        if (!platform::file_identity(fd, dev, ino)) return nullptr;   // unreadable identity: read it cached
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& ep : entries) {
            Entry& e = *ep;
            if (e.fd != fd) continue;
            if (e.dev != dev || e.ino != ino) {
                // the number names another file now: the old handle retires with the cache, never under a job that
                // may still hold it
                const int old = e.active_fd.load(std::memory_order_relaxed);
                if (e.unbuffered) retired.push_back(old);
                const int d = platform::open_unbuffered(fd);
                e.active_fd.store(d < 0 ? fd : d, std::memory_order_release);
                e.unbuffered = d >= 0;
                e.dev = dev;
                e.ino = ino;
                e.degraded = false;
            }
            return &e;
        }
        const int d = platform::open_unbuffered(fd);
        entries.push_back(std::make_unique<Entry>(fd, d < 0 ? fd : d, dev, ino, d >= 0));
        return entries.back().get();
    }

    /// The descriptor a job reads through. `fallback_fd` is the source's own descriptor.
    int read_fd(const Entry* e, int fallback_fd) const {
        return e ? e->active_fd.load(std::memory_order_acquire) : fallback_fd;
    }

    /// `read_fd` is the descriptor the job read through. Nothing closes here: a worker may hold that handle, and a
    /// descriptor closed under a running pread can come back as some other file. Keep it in retired for the dtor.
    void mark_failed(Entry* e, int read_fd) {
        if (e == nullptr) return;
        std::lock_guard<std::mutex> lk(mu);
        if (!e->unbuffered || e->degraded || e->active_fd.load(std::memory_order_acquire) != read_fd) return;
        e->degraded = true;
        ++failed;
        retired.push_back(read_fd);
        e->unbuffered = false;
        e->active_fd.store(e->fd, std::memory_order_release);
        basalt::log::warn("prefill", "unbuffered read failed on fd %d: its experts read through the file cache", read_fd);
    }

    ~DirectFdCache() {
        for (const auto& ep : entries) {
            const Entry& e = *ep;
            if (e.unbuffered) platform::close_fd(e.active_fd.load(std::memory_order_relaxed));
        }
        for (int fd : retired) platform::close_fd(fd);
    }

    std::mutex mu;
    // unique_ptr keeps an Entry address stable while jobs from a batch point at it.
    std::vector<std::unique_ptr<Entry>> entries;
    std::vector<int> retired;              // handles taken out of service, closed with the cache
    std::atomic<uint64_t> failed{0};       // files demoted to the file cache after a direct read failed
};

}  // namespace basalt::prefill
