// src/next/data/picture.hpp - a picture as the model reads it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::next {

/// A picture's rows, nx * ny of them, `width` floats each. In a file: 'SVE1', the row count, nx, ny and the width as
/// int32, then the rows; a file holds the records of a request's pictures one after another.
struct Picture {
    int32_t nx = 0, ny = 0;
    std::vector<float> rows;
    double ms = 0;   ///< what its encode took
};

struct ImageFile {
    std::string name;
    std::vector<uint8_t> bytes;
};

struct Pictures {
    std::vector<Picture> all;
    std::string error;
};

}  // namespace basalt::next
