// src/next/calc/conversation.hpp - how a conversation moves from call to call.
#pragma once

#include "next/data/conversation.hpp"

namespace basalt::next {

/// What brings `c` to position `to`.
Settling settle(const Conversation& c, int64_t to);
/// `c` once that is done.
Conversation settled(Conversation c, int64_t to);

/// The positions the caches have memory for while the conversation is at `pos`.
int64_t cells_for(int64_t pos, int64_t context, const CacheSteps& s);

}  // namespace basalt::next
