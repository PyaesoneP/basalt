// src/next/act/watchdog.hpp - ends an engine whose request has stopped moving, so that its server starts it again.
//
// The host and the card wait on each other through flags; a fault there does not crash, it spins. Threads: the watch has one
// that ends with the process.
#pragma once

namespace basalt::next {

/// Watches from here on: a minute without a beat (core::progress) while busy ends the process, with a report of where it was.
void start_watchdog();

/// Work the watchdog looks at, until the end of the scope.
class Busy {
public:
    explicit Busy(const char* what);
    ~Busy();
    Busy(const Busy&) = delete;
    Busy& operator=(const Busy&) = delete;
};

}  // namespace basalt::next
