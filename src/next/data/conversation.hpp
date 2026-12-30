// src/next/data/conversation.hpp - where a conversation stands on the card.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::next {

/// Rows [0, pos) are kept: they are in the caches and the running state. The last window's `rows` rows from `pos` on are in
/// the caches; the next call's position says how many of them are kept.
struct Conversation {
    int64_t pos = 0;
    int rows = 0;
    bool known = true;    ///< false from a call's start until it succeeds
};

/// How the caches' memory follows a conversation, in positions.
struct CacheSteps {
    int64_t least = 0;    ///< always there
    int64_t ahead = 0;    ///< there past the conversation's own
    int64_t step = 1;     ///< a growth is a multiple of
};

/// What brings a conversation to a call's position.
struct Settling {
    enum What { Nothing, Reset, Keep, Refused } what = Nothing;
    int kept = 0;          ///< Keep: the last window's rows that stay
    std::string why;       ///< Refused
};

}  // namespace basalt::next
