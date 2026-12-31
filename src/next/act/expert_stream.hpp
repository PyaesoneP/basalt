// src/next/act/expert_stream.hpp - experts whose order is known ahead, copied one after another through a ring of VRAM.
//
// Entries are numbered from open() on, in the order they were fed. The card reads an entry's copy after take(), and its
// memory is another's from release() on.
//
// Threads: one that queues the copies on a stream of its own, beside the copier's readers; everything else is the caller's.
// Between the two streams stand events, `events` of each kind in turn. An event may be recorded again before a wait for its
// earlier use is queued: that wait is then only longer, for a recording is queued after all that its own work waits for.
#pragma once

#include "next/act/blob_copier.hpp"
#include "next/act/device.hpp"
#include "next/calc/ring.hpp"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::next {

class ExpertStream {
public:
    /// The copies' stream, the stream that reads them, and the first of `events` events for each side.
    struct Lanes {
        int copies = 0, reads = 0;
        int copied = 0, used = 0, events = 0;
    };
    ExpertStream(Device& card, BlobCopier& copier, std::vector<uint64_t> layer_bytes, Lanes lanes);
    ~ExpertStream();

    /// The ring's memory.
    void open(uint64_t at, uint64_t bytes);
    /// What comes after all fed before, whose copies are queued on return.
    void feed(const std::vector<Blob>& blobs);
    /// The entries fed so far.
    int64_t fed() const { return (int64_t) at_.size(); }
    uint64_t address(int64_t entry) const { return at_[(size_t) entry]; }
    /// What the reading stream does next finds the entries before `upto` in their places.
    void take(int64_t upto);
    /// What the reading stream was given so far is the last to read the entries before `upto`.
    void release(int64_t upto);
    /// Ends the copies, on every way out.
    void close();

private:
    void copy_all();
    void copy_list(const std::vector<Blob>& blobs, int64_t first);
    void wait_free(int64_t after);
    void tell_copied(int64_t upto);
    bool stopped();
    /// (under the lock)
    bool released(int64_t before) const { return before == 0 || (!released_.empty() && released_.back() >= before); }

    Device& card_;
    BlobCopier& copier_;
    const std::vector<uint64_t> layer_bytes_;
    const Lanes lanes_;
    Ring ring_;
    uint64_t base_ = 0;
    std::vector<uint64_t> at_;        // [entry] its address
    std::vector<int64_t> after_;      // [entry] the entries that have to be released before its copy
    int64_t taken_ = 0;

    std::mutex mu_;
    std::condition_variable changed_;
    std::vector<Blob> next_;          // fed, not begun
    std::vector<int64_t> copied_, released_;   // the entries before these are, at each signal
    int64_t queued_ = 0;              // entries whose copies are queued
    bool stop_ = false;
    std::exception_ptr failed_;
    int64_t waited_ = -1;             // the copies wait for this release already
    std::thread copies_;
};

}  // namespace basalt::next
