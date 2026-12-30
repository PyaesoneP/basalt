// src/next/calc/conversation.hpp - how a conversation moves from call to call.
#pragma once

#include "next/data/conversation.hpp"

namespace basalt::next {

/// What brings `c` to position `to`.
Settling settle(const Conversation& c, int64_t to);
/// `c` once that is done.
Conversation settled(Conversation c, int64_t to);

}  // namespace basalt::next
