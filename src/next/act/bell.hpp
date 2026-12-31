// src/next/act/bell.hpp - the thread that computes what the card asks the CPU for in the middle of a window.
//
// The card rings (`ring`: 1 | layer << 8 | rows << 16) and waits for `done` to reach its ticket. The thread spins on the
// ring while windows run and naps a millisecond at a time once none has for a while.
//
// Threads: `visit` runs on the bell's thread, everything else on the caller's. What a visit reads may change only while
// no window runs.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace basalt::next {

/// The hand-off's words in mapped RAM; a non-zero `abort` releases every wait on the card.
struct BellWords {
    uint32_t *ring = nullptr, *ticket = nullptr, *done = nullptr, *abort = nullptr;
};

class Bell {
public:
    Bell(const BellWords& words, std::function<void(int layer, int rows)> visit);
    ~Bell();
    Bell(const Bell&) = delete;
    Bell& operator=(const Bell&) = delete;

    /// A window is about to run: the thread listens without naps.
    void wake();
    /// Throws what a visit threw; the card's waits are released from then on, so no later window is right.
    void check() const;

private:
    void listen();
    void answer(uint32_t ring);
    void nap(uint32_t seen);

    BellWords words_;
    std::function<void(int, int)> visit_;
    std::atomic<bool> stop_{false}, napping_{false};
    std::atomic<uint32_t> wakes_{0};
    std::mutex nap_mu_;
    std::condition_variable nap_cv_;
    mutable std::mutex failed_mu_;
    std::string failed_;
    std::thread thread_;
};

}  // namespace basalt::next
