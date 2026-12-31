// src/next/data/ring.hpp - a range of memory that a sequence of pieces passes through, each whole, the oldest leaving first.
#pragma once

#include <cstdint>
#include <deque>

namespace basalt::next {

struct Ring {
    struct Piece {
        uint64_t at = 0, end = 0;
    };
    uint64_t bytes = 0;
    int64_t first = 0;         ///< the pieces before it have left
    std::deque<Piece> held;    ///< the pieces from `first` on
};
/// A piece's place, free once the pieces before `after` are out of use.
struct RingPlace {
    uint64_t at = 0;
    int64_t after = 0;
};

}  // namespace basalt::next
