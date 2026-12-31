// src/models/mistral5/next/data/vision.hpp - the image tower's weights and the buffers a picture is encoded in.
#pragma once

#include "models/mistral5/next/data/weights.hpp"

namespace basalt::mistral5 {

struct TowerLayer {
    const float *attn_norm = nullptr, *ff_norm = nullptr;
    Bf16 qkv, out, gate_up, down;   ///< gate_up: the gate's rows, then the values'
};
/// What lies before the first layer and after the last one.
struct TowerEnds {
    Bf16 patch, merger, adapter_in, adapter_out;
    const float *first_norm = nullptr, *last_norm = nullptr;
};

/// A picture in patches.
struct PatchGrid {
    int x = 0, y = 0;
    int patches() const { return x * y; }
};

/// On the card. The layers take turns in two places; the last three groups are used one after another, in the same memory.
struct TowerWork {
    TowerLayer layer[2];
    TowerEnds ends;
    float* rows = nullptr;                                                              ///< [patches][width]: the stream
    uint16_t *normed = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;               ///< the same shape
    float* product = nullptr;                                                           ///< a chunk's
    uint16_t* gated = nullptr;
    float *planar = nullptr, *patch_rows = nullptr;
    uint16_t* patch_in = nullptr;
    float* scores = nullptr;                                                            ///< [heads][queries][patches]
    uint16_t* chances = nullptr;
    float *merged = nullptr, *out = nullptr;                                            ///< [patches / 4][the model's width]
    uint16_t* merged_in = nullptr;
};

}  // namespace basalt::mistral5
