// src/next/act/ram.hpp - a server's part in keeping RAM free for the rest of the machine.
//
// Threads: the caller's; the readings come from the platform's guard, which has its own.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::next {

class RamGuard {
public:
    /// Judges the free RAM against `floor` bytes from now on (0: never). `give`: what the server gives up when it is short.
    RamGuard(uint64_t floor, std::function<void()> give);

    /// Free RAM went below the floor since the last call: that is given up, and what the heap keeps goes back to the system.
    void shed();
    /// Before a request: waits, for half a minute at most, until the RAM is back above the floor. One that `continues` the
    /// reply before it does not wait, nor one after a whole wait that did not help. False: `stop` ended the wait.
    bool wait(bool continues, const std::function<bool()>& stop);

    /// Whether so little RAM is free that the request has to end; stays true until forget().
    bool critical();
    bool was_critical() const { return critical_; }
    void forget() { critical_ = false; }
    /// Why a request ended so, for its client.
    std::string why() const;

private:
    std::function<void()> give_;
    uint64_t free_then_ = 0, own_then_ = 0;   // when the engine was ready
    uint64_t drops_ = 0;
    bool stays_low_ = false, critical_ = false;
};

}  // namespace basalt::next
