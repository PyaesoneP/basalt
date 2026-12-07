// The prompt stager's direct descriptor cache: a read through the unbuffered handle gets the file's bytes, a blob on
// the pack's 256-byte grid is read from an aligned span and handed back at its shift, a failure demotes the file to
// the source descriptor, and a reused descriptor number is revalidated before its old handle is trusted.
#include "basalt/prefill/stager.hpp"

#include "basalt/platform/direct_file.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#endif

namespace {

constexpr size_t kBytes = 8192;

bool make_file(const std::string& path, uint8_t salt) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::vector<uint8_t> data(kBytes);
    for (size_t i = 0; i < kBytes; ++i) data[i] = (uint8_t) (i * 31 + salt);
    const bool ok = std::fwrite(data.data(), 1, kBytes, f) == kBytes;
    std::fclose(f);
    return ok;
}

bool contains(const std::vector<int>& fds, int fd) {
    return std::find(fds.begin(), fds.end(), fd) != fds.end();
}

bool closed_fd(int fd) {
#if defined(_WIN32)
    return _get_osfhandle(fd) == -1;
#else
    errno = 0;
    return ::fcntl(fd, F_GETFD) == -1 && errno == EBADF;
#endif
}

}  // namespace

int main() {
    int failures = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };

    const std::string path = basalt::platform::temp_dir() + "/prefill_stager_direct_test.bin";
    const std::string replacement = path + ".replacement";
    check("fixture", make_file(path, 7));
    check("replacement fixture", make_file(replacement, 19));
    const int fd = basalt::platform::open_fd_utf8(path);
    check("open", fd >= 0);

    basalt::prefill::DirectFdCache cache;
    basalt::prefill::DirectFdCache::Entry* entry = cache.get(fd);
    check("cache entry", entry != nullptr);
    const int direct = cache.read_fd(entry, fd);
    check("read descriptor", direct >= 0);
    check("cached entry", cache.get(fd) == entry);
    check("no descriptor", cache.get(-1) == nullptr);

    uint8_t* buf = (uint8_t*) basalt::platform::DirectFile::alloc_aligned(kBytes);
    check("aligned buffer", buf != nullptr);
    if (buf != nullptr) {
        std::memset(buf, 0, kBytes);
        basalt::prefill::Stager::Job job;
        job.bytes = kBytes;
        job.fd = fd;
        job.entry = entry;
        check("initial read", basalt::prefill::Stager::read_file(job, cache.read_fd(entry, fd), buf));
        bool same = true;
        for (size_t i = 0; i < kBytes; ++i) same = same && buf[i] == (uint8_t) (i * 31 + 7);
        check("read bytes", same);
        basalt::platform::DirectFile::free_aligned(buf);
    }

    // A pack places its blobs on a 256-byte grid, so a blob's offset and length are not on the block grid an
    // unbuffered read requires. The read must fetch the aligned span, leave the blob at its shift, and not demote
    // the file.
    {
        constexpr size_t kShift = 256, kSpanBytes = 769;
        uint8_t* span = (uint8_t*) basalt::platform::DirectFile::alloc_aligned(kBytes);
        check("span buffer", span != nullptr);
        if (span != nullptr && entry != nullptr) {
            const bool was_unbuffered = entry->unbuffered;
            basalt::prefill::Stager::Job job;
            job.bytes = kSpanBytes;
            job.fd = fd;
            job.off = kShift;
            job.entry = entry;
            check("256-grid read", basalt::prefill::Stager::read_file(job, cache.read_fd(entry, fd), span));
            bool same = true;
            for (size_t i = 0; i < kSpanBytes; ++i)
                same = same && span[kShift + i] == (uint8_t) ((kShift + i) * 31 + 7);
            check("256-grid read bytes", same);
            check("256-grid read stays direct", !was_unbuffered || (entry->unbuffered && !entry->degraded));
        }
        if (span != nullptr) basalt::platform::DirectFile::free_aligned(span);
    }

    // A direct failure changes the entry seen by jobs that have not begun their read. The old descriptor stays in
    // retired so the cache destructor, not a racing worker, closes it.
    if (entry != nullptr && entry->unbuffered) {
        const int failed_fd = cache.read_fd(entry, fd);
        const uint64_t before = cache.failed.load();
        basalt::prefill::Stager::Job queued;
        queued.bytes = kBytes;
        queued.fd = fd;
        queued.entry = entry;
        cache.mark_failed(entry, failed_fd);
        check("failure demotes to source fd",
              cache.read_fd(entry, fd) == fd && !entry->unbuffered && entry->degraded);
        check("failure counted once", cache.failed.load() == before + 1);
        check("demoted fd retained for destructor", contains(cache.retired, failed_fd));
        check("queued job sees buffered fd", cache.read_fd(queued.entry, queued.fd) == fd);
        cache.mark_failed(entry, failed_fd);
        check("repeat failure does not duplicate retirement",
              cache.failed.load() == before + 1 && std::count(cache.retired.begin(), cache.retired.end(), failed_fd) == 1);
    } else {
        check("unbuffered unavailable uses source fd", entry != nullptr && cache.read_fd(entry, fd) == fd);
    }

    // A source descriptor number may be reused for a different pack file. The same cache entry must revalidate it,
    // retire its old owned handle, and point at the new file.
    const int reuse_fd = basalt::platform::open_fd_utf8(path);
    check("open for reuse", reuse_fd >= 0);
    basalt::prefill::DirectFdCache reuse_cache;
    basalt::prefill::DirectFdCache::Entry* before_reuse = reuse_cache.get(reuse_fd);
    check("reuse entry", before_reuse != nullptr);
    const int old_read_fd = reuse_cache.read_fd(before_reuse, reuse_fd);
    const uint64_t old_dev = before_reuse == nullptr ? 0 : before_reuse->dev;
    const uint64_t old_ino = before_reuse == nullptr ? 0 : before_reuse->ino;
    const bool old_unbuffered = before_reuse != nullptr && before_reuse->unbuffered;
    basalt::platform::close_fd(reuse_fd);
    const int replacement_fd = basalt::platform::open_fd_utf8(replacement);
    check("descriptor number reused", replacement_fd == reuse_fd);
    basalt::prefill::DirectFdCache::Entry* after_reuse = reuse_cache.get(replacement_fd);
    check("reused entry is revalidated",
          after_reuse == before_reuse && after_reuse != nullptr &&
          (after_reuse->dev != old_dev || after_reuse->ino != old_ino));
    if (old_unbuffered)
        check("old direct handle retired on reuse", contains(reuse_cache.retired, old_read_fd));
    else
        check("buffered handle needs no retirement", !contains(reuse_cache.retired, old_read_fd));
    basalt::platform::close_fd(replacement_fd);

    // Regression for the ownership bug: after a demotion the cache must close the old O_DIRECT descriptor at its
    // destruction, rather than losing it when active_fd switches back to the borrowed source descriptor.
    int retired_fd = -1;
    const int cleanup_source = basalt::platform::open_fd_utf8(path);
    check("open for cleanup", cleanup_source >= 0);
    {
        basalt::prefill::DirectFdCache cleanup_cache;
        basalt::prefill::DirectFdCache::Entry* cleanup_entry = cleanup_cache.get(cleanup_source);
        if (cleanup_entry != nullptr && cleanup_entry->unbuffered) {
            retired_fd = cleanup_cache.read_fd(cleanup_entry, cleanup_source);
            cleanup_cache.mark_failed(cleanup_entry, retired_fd);
            check("cleanup fd is retained", contains(cleanup_cache.retired, retired_fd));
        } else {
            check("cleanup uses buffered fallback when direct is unavailable", cleanup_entry != nullptr);
        }
    }
    if (retired_fd >= 0)
        check("demoted descriptor closed by destructor", closed_fd(retired_fd));
    basalt::platform::close_fd(cleanup_source);

    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    std::remove(replacement.c_str());
    return failures == 0 ? 0 : 1;
}
