// src/models/mistral5/next/act/tower.hpp - the image tower: its weights stay in the pack, and each picture reads them layer by
// layer through two page-locked buffers, a layer's copy to the card beside the pass of the one before.
//
// Threads: the caller's, and one that reads the next layer while the card computes.
#pragma once

#include "models/mistral5/next/act/model.hpp"
#include "models/mistral5/next/calc/vision.hpp"

namespace basalt::mistral5 {

class Tower {
public:
    Tower(next::Device& card, const Model& model);
    ~Tower();
    Tower(const Tower&) = delete;
    Tower& operator=(const Tower&) = delete;

    /// The card's memory a picture is encoded in.
    uint64_t room(const vision::Image& picture) const;
    next::Picture encode(const vision::Image& picture, uint8_t* memory);

private:
    std::vector<float> embedding(int token) const;
    void read(const std::vector<Placed>& tensors) const;

    next::Device& card_;
    const Model& model_;
    const Spec& s_;
    uint64_t layer_bytes_ = 0, ends_bytes_ = 0;
    next::Region ram_;                    // a layer, a layer, the tower's ends
    void* blas_;
};

/// An image file as the release's processor sees it. Throws a refused Failure.
vision::Image open_picture(const next::ImageFile& file);

}  // namespace basalt::mistral5
