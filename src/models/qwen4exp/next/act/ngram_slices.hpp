// src/models/qwen4exp/next/act/ngram_slices.hpp - the n-gram rows of a long prompt, read from the drive a few slices ahead.
//
// Threads: one that gathers slice after slice into page-locked buffers; the caller takes them in the same order.
#pragma once

#include "models/qwen4exp/next/act/ngrams.hpp"
#include "next/act/device.hpp"

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::qwen4exp {

/// Rows [first, first + rows) of what is read.
struct NgramSlice {
    int64_t first = 0;
    int rows = 0;
};

class NgramSlices {
public:
    static constexpr int kSliceRows = 2048, kAhead = 4;
    /// `passed`: the first of kAhead events that say a buffer's copy to the card is done.
    NgramSlices(next::Device& card, Ngrams& table, int width, int passed);
    ~NgramSlices() { close(); }

    /// Starts on the slices of `tokens`, which follow `past`.
    void open(std::vector<int32_t> tokens, const Past& past, std::vector<NgramSlice> slices);
    /// [rows][width] of slice i, in page-locked RAM.
    const float* take(int i);
    /// The card's copy of slice i is queued, and its event after it.
    void copied(int i);
    int event_of(int i) const { return passed_ + i % kAhead; }
    void close();

private:
    void gather();

    next::Device& card_;
    Ngrams& table_;
    const int width_, passed_;
    next::Region buffers_;
    std::vector<int32_t> tokens_;
    Past past_ = kNoPast;
    std::vector<NgramSlice> slices_;
    std::mutex mu_;
    std::condition_variable changed_;
    int read_ = 0, copied_ = 0;
    bool stop_ = false;
    std::string failed_;
    std::thread thread_;
};

}  // namespace basalt::qwen4exp
