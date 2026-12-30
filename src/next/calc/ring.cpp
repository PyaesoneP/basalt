// src/next/calc/ring.cpp - see ring.hpp.
#include "next/calc/ring.hpp"

namespace basalt::next {

RingPlace place_next(Ring& r, uint64_t bytes) {
    uint64_t at = r.held.empty() ? 0 : r.held.back().end;
    const auto leave = [&] { r.held.pop_front(), ++r.first; };
    if (at + bytes > r.bytes) {
        while (!r.held.empty() && r.held.front().at >= at) leave();   // the lap before's last pieces
        at = 0;
    }
    while (!r.held.empty() && r.held.front().at < at + bytes && r.held.front().end > at) leave();
    r.held.push_back({at, at + bytes});
    return {at, r.first};
}

}  // namespace basalt::next
