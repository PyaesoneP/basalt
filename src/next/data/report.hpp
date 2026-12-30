// src/next/data/report.hpp - what a request came to.
#pragma once

#include "next/data/engine.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::next {

struct Report {
    int64_t prompt = 0, reused = 0, read = 0;   ///< tokens: the prompt's, held before, read now
    int64_t made = 0, windows = 0, offered = 0, accepted = 0, relaxed = 0;
    double prompt_ms = 0, decode_ms = 0;
    std::string finish;                         ///< stop, length, cancel or error
    ExpertUse experts;                          ///< while it was written
    size_t checkpoints = 0;                     ///< kept after it
    int64_t yielded = -1;                       ///< its read gave way to another one after so many tokens (-1: it did not)
};

/// The windows of one width.
struct WidthTally {
    int64_t windows = 0, kept = 0;   ///< kept: drafts that stood
    double ms = 0;                   ///< with the wait for the drafts after it
};

/// One window, with the time to choose its drafts, to run it, and up to the next one.
struct WindowTimes {
    int rows = 0, kept = 0;      ///< kept: drafts that stood
    bool repeat = false;         ///< they came from an earlier repeat of the text
    double before = 0, run = 0, after = 0;
};

}  // namespace basalt::next
