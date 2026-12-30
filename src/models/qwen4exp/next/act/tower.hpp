// src/models/qwen4exp/next/act/tower.hpp - the image tower: its weights wait in page-locked RAM and are on the card, in memory
// a caller lends, only while pictures are encoded.
//
// Threads: the caller's.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "models/qwen4exp/next/calc/pictures.hpp"
#include "next/data/picture.hpp"

namespace basalt::qwen4exp {

class Tower {
public:
    /// The tower of the pack's section `projector`, for rows of `width`. One picture of the largest size is encoded, so what
    /// its kernels keep on the card is there before the rest of it is shared out.
    Tower(const core::FileRange& projector, int width);

    /// The card's memory for pictures of up to `tokens`.
    uint64_t room(int tokens) const { return encoder_.arena_bytes(tokens); }
    /// Encodes in the room(most_tokens(all)) bytes at `memory`.
    std::vector<next::Picture> encode(const std::vector<Patches>& all, uint8_t* memory);

private:
    vision::CudaEncoder encoder_;
    int width_;
};

/// The patches of an image file. Throws a refused Failure.
Patches open_picture(const next::ImageFile& file);

}  // namespace basalt::qwen4exp
