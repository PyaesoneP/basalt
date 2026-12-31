// src/next/act/window_log.hpp - what each window of a reply did, for the tools that ask for it: --draft-log writes a line a
// window to a file, --diag-logit-hash a hash of each kept row's logits to stderr.
//
// Threads: the caller's.
#pragma once

#include "next/act/engine.hpp"
#include "next/data/report.hpp"

#include <cstdio>
#include <memory>

namespace basalt::next {

class WindowLog {
public:
    explicit WindowLog(const Options& o);

    /// A reply begins, of windows of up to `most` rows.
    void begin(double temperature, int most);
    /// The last window's rows from position `at` on, `n` of them kept: before the next one.
    void rows(Engine& engine, int64_t at, int n);
    void window(const WindowTimes& w);

private:
    struct Close {
        void operator()(std::FILE* f) const { std::fclose(f); }
    };
    std::unique_ptr<std::FILE, Close> file_;
    bool hashes_ = false;
};

}  // namespace basalt::next
