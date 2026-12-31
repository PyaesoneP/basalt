// src/next/act/failure.hpp - how an executor reports that it could not carry out a plan.
#pragma once

#include <stdexcept>
#include <string>

namespace basalt::next {

/// Thrown by the executors and caught once, where a request or the start ends.
struct Failure : std::runtime_error {
    explicit Failure(const std::string& why, bool refused = false) : std::runtime_error(why), refused(refused) {}
    bool refused;   ///< the request or the settings were at fault, and nothing has changed
};

}  // namespace basalt::next
