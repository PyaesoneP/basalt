// src/models/mistral5/next/data/conversation.hpp - where a conversation stands on the card.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::mistral5 {

/// Rows [0, pos) are kept: they are in the caches and the running state. The last window's `rows` rows from `pos` on are in
/// the caches; the next call's position says how many of them are kept.
struct Conversation {
    int64_t pos = 0;
    int rows = 0;
    bool known = true;    ///< false from a call's start until it succeeds
    int64_t cells = 0;    ///< positions the caches have memory for
};

/// What brings a conversation to a call's position.
struct Settling {
    enum What { Nothing, Reset, Keep, Refused } what = Nothing;
    int kept = 0;          ///< Keep: the last window's rows that stay
    std::string why;       ///< Refused
};

}  // namespace basalt::mistral5
