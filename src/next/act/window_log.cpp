// src/next/act/window_log.cpp - see window_log.hpp.
#include "next/act/window_log.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "next/calc/report.hpp"

namespace basalt::next {

WindowLog::WindowLog(const Options& o) : hashes_(o.diag_logit_hash) {
    if (o.draft_log.empty()) return;
    file_.reset(platform::open_file_utf8(o.draft_log, "ab"));
    if (!file_) throw Failure("--draft-log: cannot write " + o.draft_log);
}

void WindowLog::begin(double temperature, int most) {
    if (!file_) return;
    std::fputs(reply_line(temperature, most).c_str(), file_.get());
    std::fflush(file_.get());
}

void WindowLog::rows(Engine& engine, int64_t at, int n) {
    if (!hashes_) return;
    for (int t = 0; t < n; ++t) log::raw("%s", hash_line(at + t, engine.logits(t)).c_str());
}

void WindowLog::window(const WindowTimes& w) {
    if (file_) std::fputs(window_line(w).c_str(), file_.get());
}

}  // namespace basalt::next
