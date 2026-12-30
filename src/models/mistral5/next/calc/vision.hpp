// src/models/mistral5/next/calc/vision.hpp - a picture through the image tower (the release's Pixtral): fitted as the
// release's processor fits it, 14-pixel patches, layers of RMS norm, attention with the 2D rotary table and a SiLU-gated
// MLP, then the 2x2 patch merger and the adapter into the model's width.
//
// The products read BF16 rows, as the release runs the tower; the stream is fp32.
#pragma once

#include "basalt/vision/preprocess.hpp"
#include "models/mistral5/next/data/vision.hpp"
#include "next/data/memory.hpp"
#include "next/data/picture.hpp"
#include "next/data/program.hpp"

namespace basalt::mistral5 {

/// The tower's tensors laid out from `at`; appended to `list` with their places.
TowerLayer place_layer(const Spec& s, int layer, next::Cursor& at, std::vector<Placed>& list);
TowerEnds place_ends(const Spec& s, next::Cursor& at, std::vector<Placed>& list);
/// All of them, without a place.
std::vector<Placed> tower_tensors(const Spec& s);

/// The patches of a w x h picture, scaled into the model's largest size first: whole merged tokens each way.
PatchGrid patch_grid(const Spec::Vision& v, int w, int h);
TowerWork lay_tower(const Spec& s, const PatchGrid& g, next::Cursor& at);
/// The picture with its colors normalized, plane after plane.
std::vector<float> planes_of(const vision::Image& picture);

/// The patches embedded: the stream's first rows. `blas`: a kernels::blas_open handle.
next::Program first_program(const Spec& s, const TowerWork& w, const PatchGrid& g, void* blas);
/// A layer with its weights in w.layer[place].
next::Program layer_program(const Spec& s, const TowerWork& w, const PatchGrid& g, int place, void* blas);
/// The stream merged and adapted into w.out.
next::Program last_program(const Spec& s, const TowerWork& w, const PatchGrid& g, void* blas);

/// A picture as the release's tokenizer writes it: `rows` of the merged tokens, [IMG_BREAK]'s embedding after each line and
/// [IMG_END]'s after the last.
next::Picture with_breaks(const std::vector<float>& rows, const PatchGrid& g, const std::vector<float>& line_end,
                          const std::vector<float>& end);
/// A picture with an alpha channel laid over white, as the release's processor pastes it.
void over_white(vision::Image& picture, const std::vector<uint8_t>& alpha);

}  // namespace basalt::mistral5
