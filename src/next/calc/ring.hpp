// src/next/calc/ring.hpp - where the next piece of a sequence goes in a ring.
#pragma once

#include "next/data/ring.hpp"

namespace basalt::next {

/// The place of the next piece, of `bytes` (at most the ring's): behind the last one, or at the ring's start where it would
/// run past the end. The ring holds it then, and no piece it covers.
RingPlace place_next(Ring& r, uint64_t bytes);

}  // namespace basalt::next
