// src/next/calc/prompt_parts.hpp - where a prompt's read stops for a checkpoint.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::next {

/// The chain's root: the first eligible turn boundary below `below`.
template <class Id>
inline int64_t root_boundary(const std::vector<Id>& ids, int64_t below, int64_t turn_token, int64_t reply_role,
                             int64_t min_tokens) {
    if (turn_token < 0 || min_tokens <= 0) return -1;
    for (int64_t i = 1; i < below && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == turn_token) {
            const bool reply = reply_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role;
            return i >= min_tokens && !reply ? i : -1;
        }
    return -1;
}

}  // namespace basalt::next
