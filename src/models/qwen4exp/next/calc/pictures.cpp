// src/models/qwen4exp/next/calc/pictures.cpp - see pictures.hpp.
#include "models/qwen4exp/next/calc/pictures.hpp"

#include "basalt/vision/mrope_positions.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

Patches patches_of(const vision::Image& picture) {
    const vision::Geometry g;
    Patches p{vision::fit_size(picture.w, picture.h, g), {}};
    std::vector<float> planes;
    vision::normalize_planar(vision::to_canvas(picture, p.canvas), planes);
    vision::patchify(planes, p.canvas, g, p.rows);
    return p;
}

std::vector<Patches> patches_of(const vision::Video& film) {
    std::vector<float> rows;
    vision::patchify_video(film.frames, (int) film.indices.size(), film.canvas, {}, rows);
    std::vector<Patches> out;
    const auto each = (ptrdiff_t) (rows.size() / (size_t) std::max(film.groups(), 1));
    for (int i = 0; i < film.groups(); ++i) out.push_back({film.canvas, {rows.begin() + i * each, rows.begin() + (i + 1) * each}});
    return out;
}

int most_tokens(const std::vector<Patches>& all) {
    int most = vision::Geometry{}.min_tokens;
    for (const Patches& p : all) most = std::max(most, p.tokens());
    return most;
}

std::vector<int32_t> places_of(const std::vector<next::Overlay>& pictures, int64_t cells) {
    std::vector<int64_t> starts;
    std::vector<vision::MediaGrid> grids;
    for (const next::Overlay& o : pictures) starts.push_back(o.pos), grids.push_back({o.rows, o.line, o.rows / o.line});
    return vision::mrope_table(starts, grids, cells);
}

}  // namespace basalt::qwen4exp
