// src/next/data/memory.hpp - addresses walked forward as buffers are laid out one after another.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::next {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kAlign = 256;   ///< every buffer starts on this grid

/// The next free address. Started at 0 a layout measures itself; started at a region's address it hands the region out.
struct Cursor {
    uint64_t at = 0;
};

}  // namespace basalt::next
