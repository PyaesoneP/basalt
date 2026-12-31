// src/next/calc/conversation.cpp - see conversation.hpp.
#include "next/calc/conversation.hpp"

#include <algorithm>

namespace basalt::next {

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

int64_t cells_for(int64_t pos, int64_t context, const CacheSteps& s) {
    return std::min(context, std::max(s.least, (pos + s.ahead + s.step - 1) / s.step * s.step));
}

}  // namespace basalt::next
