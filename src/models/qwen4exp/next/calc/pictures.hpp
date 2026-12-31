// src/models/qwen4exp/next/calc/pictures.hpp - pictures and videos as the tower takes them, and the places their rows have.
#pragma once

#include "basalt/vision/preprocess.hpp"
#include "basalt/vision/video.hpp"
#include "next/data/engine.hpp"

#include <cstdint>
#include <vector>

namespace basalt::qwen4exp {

/// A picture cut for the tower, or two frames of a video.
struct Patches {
    vision::Size canvas;
    std::vector<float> rows;
    int nx() const { return canvas.w / 32; }
    int ny() const { return canvas.h / 32; }
    int tokens() const { return nx() * ny(); }
};
Patches patches_of(const vision::Image& picture);
/// Two frames after two, the last one twice for an odd count.
std::vector<Patches> patches_of(const vision::Video& film);
/// The tokens the tower's buffers need room for.
int most_tokens(const std::vector<Patches>& all);

/// State::places of a conversation with these pictures: text goes on after a picture at the end of its longer side.
std::vector<int32_t> places_of(const std::vector<next::Overlay>& pictures, int64_t cells);

}  // namespace basalt::qwen4exp
