// src/next/act/watchdog.cpp - see watchdog.hpp.
#include "next/act/watchdog.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>

namespace basalt::next {
namespace {

using namespace std::chrono_literals;
constexpr const char* kTag = "basalt serve";
constexpr auto kLongest = 60s;   // a step - a prompt's layer, a window - takes seconds at most

std::string stage() {
    const core::Progress& p = core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string(p.detail.load());
    if (const int64_t chunk = p.chunk.load(); chunk >= 0) s += " of the prompt chunk from token " + std::to_string(chunk);
    return s;
}

void report_parts() {
    if (const auto f = core::diag_pool_fn().load()) f(log::stream());
    if (const auto f = core::diag_verify_fn().load()) f(log::stream());
    const platform::ThreadWaits w = platform::threads_in_disk_wait();
    std::string where;
    for (const auto& [name, n] : w.where) where += " " + name + " x" + std::to_string(n);
    log::error(kTag, "%d of %d threads wait on the disk%s", w.waiting, w.threads, where.c_str());
    const platform::ProcessMemory m = platform::process_memory();
    log::error(kTag, "%llu MiB resident, %llu MiB in swap, %llu MiB of RAM available, %llu major page faults so far",
               (unsigned long long) m.rss_mib, (unsigned long long) m.commit_mib, (unsigned long long) m.avail_mib,
               (unsigned long long) m.faults);
}

void watch() {
    core::Progress& p = core::progress();
    uint64_t beats = p.beats.load(), layers = p.ticks.load();
    auto since = std::chrono::steady_clock::now();
    for (;; std::this_thread::sleep_for(1s)) {
        const auto now = std::chrono::steady_clock::now();
        const uint64_t b = p.beats.load();
        if (!p.busy.load() || b != beats) {
            beats = b, layers = p.ticks.load(), since = now;
            continue;
        }
        if (now - since < kLongest) continue;
        log::error(kTag, "no progress for %d s during a request (engine %s, stage \"%s\" for %lld s, %llu layers served since the "
                   "last finished step): the engine ends, so that the server starts it again", (int) kLongest.count(), BASALT_VERSION,
                   stage().c_str(), (long long) ((core::progress_now_ms() - p.since_ms.load()) / 1000),
                   (unsigned long long) (p.ticks.load() - layers));
        report_parts();
        std::this_thread::sleep_for(2s);
        log::error(kTag, "2 s later:");
        report_parts();
        core::release_gpu_waits(log::stream());   // no kernel that spins outlives the process
        std::abort();
    }
}

}  // namespace

void start_watchdog() { std::thread(watch).detach(); }

Busy::Busy(const char* what) {
    core::progress_beat();
    core::progress_at(what);
    core::progress().busy = true;
}

Busy::~Busy() {
    core::progress().busy = false;
    core::progress_at("idle");
}

}  // namespace basalt::next
