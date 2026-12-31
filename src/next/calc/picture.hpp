// src/next/calc/picture.hpp - pictures between their file, the prompt's pad tokens and the rows a read overlays.
#pragma once

#include "next/data/engine.hpp"
#include "next/data/picture.hpp"
#include "next/data/prompt.hpp"

namespace basalt::next {

/// The bytes of a picture's record.
std::vector<uint8_t> picture_record(const Picture& p, int width);
/// The records of a file of rows `width` wide.
Pictures read_records(const std::vector<uint8_t>& file, int width);

/// Where pictures land in a prompt: each on the next run of its pad token. `overlays` point into `pictures`.
struct Placed {
    std::vector<Image> images;
    std::vector<Overlay> overlays;
    std::string error;
};
Placed place_pictures(const std::vector<int32_t>& ids, const std::vector<int64_t>& pads, const Pictures& pictures);

/// The parts of `all` inside [pos, pos + rows), with positions from `pos` on.
std::vector<Overlay> overlays_in(const std::vector<Overlay>& all, int64_t pos, int64_t rows, int width);

}  // namespace basalt::next
