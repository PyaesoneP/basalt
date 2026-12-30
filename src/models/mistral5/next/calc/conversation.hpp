// src/models/mistral5/next/calc/conversation.hpp - how a conversation moves from call to call.
#pragma once

#include "models/mistral5/next/data/conversation.hpp"

namespace basalt::mistral5 {

/// What brings `c` to position `to`.
Settling settle(const Conversation& c, int64_t to);
/// `c` once that is done.
Conversation settled(Conversation c, int64_t to);

}  // namespace basalt::mistral5
