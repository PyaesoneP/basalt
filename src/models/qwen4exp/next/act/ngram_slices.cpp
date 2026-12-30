// src/models/qwen4exp/next/act/ngram_slices.cpp - see ngram_slices.hpp.
#include "models/qwen4exp/next/act/ngram_slices.hpp"

#include <utility>

namespace basalt::qwen4exp {

NgramSlices::NgramSlices(next::Device& card, Ngrams& table, int width, int passed)
    : card_(card), table_(table), width_(width), passed_(passed),
      buffers_(next::Region::on_host((uint64_t) kAhead * kSliceRows * (uint64_t) width * 4, next::Host::Pinned, "no RAM for a prompt's n-gram rows")) {}

void NgramSlices::open(std::vector<int32_t> tokens, const Past& past, std::vector<NgramSlice> slices) {
    close();
    tokens_ = std::move(tokens), past_ = past, slices_ = std::move(slices);
    read_ = copied_ = 0, stop_ = false, failed_.clear();
    thread_ = std::thread([this] { gather(); });
}

void NgramSlices::close() {
    if (!thread_.joinable()) return;
    {
        const std::lock_guard lock(mu_);
        stop_ = true;
    }
    changed_.notify_all();
    thread_.join();
}

const float* NgramSlices::take(int i) {
    std::unique_lock lock(mu_);
    changed_.wait(lock, [&] { return read_ > i || !failed_.empty(); });
    if (read_ <= i) throw next::Failure(failed_);
    return buffers_.as<float>() + (int64_t) (i % kAhead) * kSliceRows * width_;
}

void NgramSlices::copied(int i) {
    {
        const std::lock_guard lock(mu_);
        copied_ = i + 1;
    }
    changed_.notify_all();
}

void NgramSlices::gather() {
    try {
        card_.use_here();
        for (int i = 0; i < (int) slices_.size(); ++i) {
            {
                std::unique_lock lock(mu_);
                changed_.wait(lock, [&] { return stop_ || copied_ > i - kAhead; });
                if (stop_) return;
            }
            if (i >= kAhead) card_.reach(event_of(i));   // what the buffer held is on the card
            const NgramSlice& s = slices_[(size_t) i];
            const int32_t* const at = tokens_.data() + s.first;
            table_.gather({at, at + s.rows}, past_after(past_, tokens_.data(), s.first), buffers_.as<float>() + (int64_t) (i % kAhead) * kSliceRows * width_);
            {
                const std::lock_guard lock(mu_);
                read_ = i + 1;
            }
            changed_.notify_all();
        }
    } catch (const std::exception& e) {
        {
            const std::lock_guard lock(mu_);
            failed_ = e.what();
        }
        changed_.notify_all();
    }
}

}  // namespace basalt::qwen4exp
