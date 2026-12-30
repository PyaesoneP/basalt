// src/models/mistral5/next/calc/conversation.cpp - see conversation.hpp.
#include "models/mistral5/next/calc/conversation.hpp"

namespace basalt::mistral5 {

Settling settle(const Conversation& c, int64_t to) {
    if (to == 0) return {Settling::Reset, 0, {}};
    if (!c.known) return {Settling::Refused, 0, "a failed call left the conversation's state unknown: start it over"};
    if (to == c.pos && c.rows == 0) return {};
    if (to > c.pos && to <= c.pos + c.rows) return {Settling::Keep, (int) (to - c.pos), {}};
    return {Settling::Refused, 0, "position " + std::to_string(to) + " is not where the conversation stands (" + std::to_string(c.pos) +
                                      (c.rows > 0 ? " and " + std::to_string(c.rows) + " rows)" : ")")};
}

Conversation settled(Conversation c, int64_t to) {
    c.pos = to, c.rows = 0;
    return c;
}

}  // namespace basalt::mistral5
