// src/models/mistral5/vision.hpp - Mistral 5's image encoder (the release's Pixtral tower): the picture fitted as the
// release's processor fits it, 14-pixel patches, 30 layers of RMS norm, attention with the 2D rotary table and a SiLU-gated
// MLP, then the final norm, the 2x2 patch merger and the GELU adapter into the model's width.
//
// The products run on cuBLAS against BF16 rows (the release runs the tower in BF16); the residual stream is fp32.
// The tower's 3.3 GB of BF16 weights stay in the pack: each encode reads them layer by layer through two pinned buffers,
// a layer's copy to the card beside the previous layer's work. Its device memory is a region it is lent (the VRAM
// expert tier's last slots, as the prompt path borrows them), sized by arena_bytes.
#pragma once

#include "basalt/vision/preprocess.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class VisionEncoder {
public:
    explicit VisionEncoder(const Mistral5Model& m);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    /// The tower's tensors checked against the pack, its reads' file, the pinned layer buffers, cuBLAS.
    bool init(std::string& err);

    /// The patch grid of a w x h picture (each side a multiple of the merge): the release's processor's count, the
    /// picture scaled into max_image_size first.
    void grid(int w, int h, int& gx, int& gy) const;
    /// The device bytes an encode of a gx x gy patch grid works in.
    size_t arena_bytes(int gx, int gy) const;

    struct Picture {
        int mx = 0, my = 0;          ///< merged tokens across and down
        std::vector<float> rows;     ///< [my * mx][n_embd]: the language model's input rows, raster order
        double ms = 0;
    };
    /// `img` (RGB) through the tower, in the device region [arena, arena + bytes) on `st`.
    bool encode(const vision::Image& img, uint8_t* arena, size_t bytes, cudaStream_t st, Picture& out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// An image file's bytes as the RGB picture the release's processor sees: decoded, an alpha channel laid over white.
bool decode_picture(const std::vector<uint8_t>& bytes, vision::Image& out, std::string& err);

}  // namespace basalt::models::mistral5
