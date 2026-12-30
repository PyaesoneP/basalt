// src/next/data/read.hpp - a long prompt cut into chunks the card reads at once, in groups that are read layer by layer.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::next {

struct Chunk {
    int64_t row = 0;   ///< its first row in the group
    int rows = 0;
    int stop = -1;     ///< the stop it ends at (-1: none)
};
/// Rows of a chunk that end where the running state is kept, at `save`, or the chunk does (null).
struct Stretch {
    int first = 0, rows = 0;
    uint8_t* save = nullptr;
};
struct ReadGroup {
    int64_t pos = 0, rows = 0;
    std::vector<Chunk> chunks;
};

}  // namespace basalt::next
