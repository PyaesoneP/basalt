// src/next/act/ram.cpp - see ram.hpp.
#include "next/act/ram.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>

namespace basalt::next {
namespace {
using platform::RamLevel;
using Clock = std::chrono::steady_clock;
constexpr const char* kTag = "basalt serve";

uint64_t own_bytes() { return (uint64_t) platform::process_memory().rss_mib << 20; }
}  // namespace

RamGuard::RamGuard(uint64_t floor, std::function<void()> give) : give_(std::move(give)), free_then_(platform::available_memory()), own_then_(own_bytes()) {
    platform::stop_memory_watchdog();   // the start's
    if (floor > 0) platform::start_ram_guard(floor);
}

void RamGuard::shed() {
    if (platform::ram_guard_level() == RamLevel::Ok || platform::ram_guard_drops() == drops_) return;
    drops_ = platform::ram_guard_drops();
    give_();
    const uint64_t before = platform::available_memory();
    platform::release_free_heap();
    const uint64_t after = platform::available_memory();
    log::info(kTag, "RAM guard: free heap returned to the OS, %llu MiB free now, %llu before", (unsigned long long) (after >> 20),
              (unsigned long long) (before >> 20));
}

bool RamGuard::wait(bool continues, const std::function<bool()>& stop) {
    uint64_t free = 0, floor = 0;
    if (platform::ram_guard_level(&free, &floor) == RamLevel::Ok) return stays_low_ = false, true;
    shed();
    if (stays_low_ || continues) return true;
    log::info(kTag, "RAM low (%llu MiB free < %llu MiB guard): the request waits up to %llu s", (unsigned long long) (free >> 20),
              (unsigned long long) (floor >> 20), (unsigned long long) (platform::kRamAdmitWaitMs / 1000));
    core::progress_at("RAM wait");
    const auto t0 = Clock::now();
    const auto waited = [&] { return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count(); };
    while (!stop() && platform::ram_admit_waits(platform::ram_guard_level(&free, &floor), waited())) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        core::progress_beat();
    }
    core::progress_at("request");
    if (stop()) return log::info(kTag, "RAM wait: the request was stopped after %.1f s", (double) waited() / 1000), false;
    stays_low_ = platform::ram_guard_level(&free, &floor) != RamLevel::Ok;
    if (stays_low_)
        log::warn(kTag, "RAM still low after %.1f s (%llu MiB free < %llu MiB guard): the request starts, and the next ones start "
                  "without waiting while it stays low", (double) waited() / 1000, (unsigned long long) (free >> 20),
                  (unsigned long long) (floor >> 20));
    else
        log::info(kTag, "RAM back after %.1f s (%llu MiB free): the request starts", (double) waited() / 1000,
                  (unsigned long long) (free >> 20));
    return true;
}

bool RamGuard::critical() {
    critical_ |= platform::ram_guard_level() == RamLevel::Critical;
    return critical_;
}

std::string RamGuard::why() const {
    uint64_t free = 0, floor = 0;
    platform::MemoryStalls stalls;
    (void) platform::ram_guard_level(&free, &floor, &stalls);
    const uint64_t now = own_bytes(), own = now - std::min(now, own_then_), gone = free_then_ - std::min(free_then_, free);
    return platform::ram_stop_message(free, floor, platform::ram_hard_floor(floor), stalls, gone - std::min(gone, own), own);
}

}  // namespace basalt::next
