// src/next/calc/drafting.hpp - how many drafts the next window may ask for.
#pragma once

#include <algorithm>

namespace basalt::next {

/// Up to one more than the window just verified used, bounded by the drafter's limit.
inline int drafts_ahead(int T, int most) {
    if (most <= 1) return 0;
    return std::clamp(std::max(T, 2), 1, most - 1);
}

}  // namespace basalt::next
