// src/next/act/bell.cpp - see bell.hpp.
#include "next/act/bell.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/platform/compiler.hpp"
#include "next/act/failure.hpp"

#include <chrono>

namespace basalt::next {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};

std::atomic_ref<uint32_t> word(uint32_t* w) { return std::atomic_ref<uint32_t>(*w); }
std::atomic<uint32_t*> g_abort{nullptr};   // the open bell's, for a process that ends in the middle of a window
}  // namespace

Bell::Bell(const BellWords& words, std::function<void(int, int)> visit)
    : words_(words), visit_(std::move(visit)), thread_([this] { listen(); }) {
    g_abort = words_.abort;
    core::release_gpu_fn() = [](std::FILE*) {
        if (uint32_t* const w = g_abort.load()) word(w).store(1, std::memory_order_release);
    };
}

Bell::~Bell() {
    g_abort = nullptr;
    word(words_.abort).store(1, std::memory_order_release);
    stop_.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(nap_mu_);
        nap_cv_.notify_all();
    }
    thread_.join();
}

void Bell::wake() {
    wakes_.fetch_add(1, std::memory_order_seq_cst);
    if (!napping_.load(std::memory_order_seq_cst)) return;
    std::lock_guard<std::mutex> lk(nap_mu_);
    nap_cv_.notify_one();
}

void Bell::check() const {
    std::lock_guard<std::mutex> lk(failed_mu_);
    if (!failed_.empty()) throw Failure("experts on the CPU: " + failed_);
}

void Bell::answer(uint32_t ring) {
    try {
        visit_((int) (ring >> 8 & 0xffu), (int) (ring >> 16));
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(failed_mu_);
        if (failed_.empty()) failed_ = e.what();
        word(words_.abort).store(1, std::memory_order_release);
    }
}

void Bell::nap(uint32_t seen) {
    std::unique_lock<std::mutex> lk(nap_mu_);
    napping_.store(true, std::memory_order_seq_cst);
    nap_cv_.wait_for(lk, kNap, [&] {
        return wakes_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_relaxed) ||
               word(words_.ring).load(std::memory_order_acquire) != 0;
    });
    napping_.store(false, std::memory_order_relaxed);
}

void Bell::listen() {
    Clock::time_point busy = Clock::now();
    uint32_t seen = wakes_.load(std::memory_order_relaxed), spins = 0;
    while (!stop_.load(std::memory_order_relaxed)) {
        if (const uint32_t ring = word(words_.ring).load(std::memory_order_acquire)) {
            const uint32_t ticket = word(words_.ticket).load(std::memory_order_relaxed);
            word(words_.ring).store(0, std::memory_order_relaxed);
            answer(ring);
            word(words_.done).store(ticket, std::memory_order_release);
            busy = Clock::now();
            continue;
        }
        platform::cpu_relax();
        if ((++spins & 63u) != 0) continue;
        const Clock::time_point now = Clock::now();
        if (const uint32_t w = wakes_.load(std::memory_order_acquire); w != seen) seen = w, busy = now;
        if (now - busy >= kSpin) nap(seen);
    }
}

}  // namespace basalt::next
