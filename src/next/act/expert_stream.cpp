// src/next/act/expert_stream.cpp - see expert_stream.hpp.
#include "next/act/expert_stream.hpp"

#include "next/calc/program.hpp"

#include <algorithm>
#include <utility>

namespace basalt::next {

namespace {
constexpr size_t kTogether = 8;   // copies that share an event

/// The first signal that covers the entries before `upto`.
int64_t signal_for(const std::vector<int64_t>& signals, int64_t upto) {
    return std::lower_bound(signals.begin(), signals.end(), upto) - signals.begin();
}
}  // namespace

ExpertStream::ExpertStream(Device& card, BlobCopier& copier, std::vector<uint64_t> layer_bytes, Lanes lanes)
    : card_(card), copier_(copier), layer_bytes_(std::move(layer_bytes)), lanes_(lanes) {}

ExpertStream::~ExpertStream() { close(); }

void ExpertStream::open(uint64_t at, uint64_t bytes) {
    close();
    base_ = at, ring_ = {}, ring_.bytes = bytes;
    at_.clear(), after_.clear(), copied_.clear(), released_.clear();
    taken_ = queued_ = 0, waited_ = -1;
    stop_ = false, failed_ = nullptr;
    copies_ = std::thread([this] { copy_all(); });
}

void ExpertStream::close() {
    if (!copies_.joinable()) return;
    {
        const std::lock_guard lock(mu_);
        stop_ = true;
    }
    changed_.notify_all();
    copies_.join();
    copier_.stop();
    next_.clear();
}

void ExpertStream::feed(const std::vector<Blob>& blobs) {
    if (blobs.empty()) return;
    std::unique_lock lock(mu_);
    changed_.wait(lock, [&] { return failed_ || queued_ == fed(); });
    if (failed_) std::rethrow_exception(failed_);
    for (const Blob& b : blobs) {
        const RingPlace p = place_next(ring_, layer_bytes_[(size_t) b.layer]);
        at_.push_back(base_ + p.at), after_.push_back(p.after);
    }
    next_ = blobs;
    changed_.notify_all();
}

void ExpertStream::take(int64_t upto) {
    if (upto <= taken_) return;
    int64_t signal = 0;
    {
        std::unique_lock lock(mu_);
        changed_.wait(lock, [&] { return failed_ || (!copied_.empty() && copied_.back() >= upto); });
        if (failed_) std::rethrow_exception(failed_);
        signal = signal_for(copied_, upto);
        taken_ = copied_[(size_t) signal];
    }
    Program p;
    on(p, lanes_.reads).wait(lanes_.copied + (int) (signal % lanes_.events));
    card_.run(p);
}

void ExpertStream::release(int64_t upto) {
    int64_t signal = 0;
    {
        const std::lock_guard lock(mu_);
        if (!released_.empty() && released_.back() >= upto) return;
        signal = (int64_t) released_.size();
    }
    Program p;
    on(p, lanes_.reads).signal(lanes_.used + (int) (signal % lanes_.events));
    card_.run(p);
    {
        const std::lock_guard lock(mu_);
        released_.push_back(upto);
    }
    changed_.notify_all();
}

// ---- the copies' thread

void ExpertStream::copy_all() {
    try {
        card_.use_here();
        for (;;) {
            std::vector<Blob> blobs;
            int64_t first = 0;
            {
                std::unique_lock lock(mu_);
                changed_.wait(lock, [&] { return stop_ || !next_.empty(); });
                if (stop_) return;
                blobs = std::exchange(next_, {}), first = queued_;
            }
            copy_list(blobs, first);
        }
    } catch (...) {
        const std::lock_guard lock(mu_);
        failed_ = std::current_exception();
    }
    changed_.notify_all();
}

void ExpertStream::copy_list(const std::vector<Blob>& blobs, int64_t first) {
    copier_.start(blobs);
    for (size_t i = 0; i < blobs.size(); ++i) {
        const int64_t entry = first + (int64_t) i;
        uint64_t to = 0;
        int64_t after = 0;
        bool free = false;
        {
            const std::lock_guard lock(mu_);
            to = at_[(size_t) entry], after = after_[(size_t) entry];
            free = released(after);
        }
        if (!free) {
            tell_copied(entry);   // their release may be what this one waits for
            std::unique_lock lock(mu_);
            changed_.wait(lock, [&] { return stop_ || released(after); });
        }
        if (stopped()) return;
        wait_free(after);
        copier_.copy((int) i, to, card_.stream(lanes_.copies));
        if ((i + 1) % kTogether == 0 || i + 1 == blobs.size()) tell_copied(entry + 1);
    }
}

bool ExpertStream::stopped() {
    const std::lock_guard lock(mu_);
    return stop_;
}

/// The copies of the entries before `upto` are queued.
void ExpertStream::tell_copied(int64_t upto) {
    if (upto == queued_) return;
    Program p;
    on(p, lanes_.copies).signal(lanes_.copied + (int) ((int64_t) copied_.size() % lanes_.events));
    card_.run(p);
    {
        const std::lock_guard lock(mu_);
        queued_ = upto;
        copied_.push_back(upto);
    }
    changed_.notify_all();
}

/// The copies' stream goes on once the entries before `after` are out of use.
void ExpertStream::wait_free(int64_t after) {
    if (after == 0) return;
    int64_t signal = 0;
    {
        const std::lock_guard lock(mu_);
        signal = signal_for(released_, after);
    }
    if (signal <= waited_) return;
    waited_ = signal;
    Program p;
    on(p, lanes_.copies).wait(lanes_.used + (int) (signal % lanes_.events));
    card_.run(p);
}

}  // namespace basalt::next
