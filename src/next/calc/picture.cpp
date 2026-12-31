// src/next/calc/picture.cpp - see picture.hpp.
#include "next/calc/picture.hpp"

#include "basalt/vision/mrope_positions.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::next {
namespace {

constexpr int32_t kMagic = 0x31455653;   // "SVE1"

uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

}  // namespace

std::vector<uint8_t> picture_record(const Picture& p, int width) {
    const int32_t head[5] = {kMagic, p.nx * p.ny, p.nx, p.ny, width};
    std::vector<uint8_t> out(sizeof head + p.rows.size() * 4);
    std::memcpy(out.data(), head, sizeof head);
    std::memcpy(out.data() + sizeof head, p.rows.data(), p.rows.size() * 4);
    return out;
}

Pictures read_records(const std::vector<uint8_t>& file, int width) {
    Pictures out;
    for (size_t at = 0; at < file.size();) {
        int32_t head[5] = {};
        if (file.size() - at >= sizeof head) std::memcpy(head, file.data() + at, sizeof head);
        if (head[0] != kMagic || head[1] < 1 || (int64_t) head[2] * head[3] != head[1] || head[4] != width) {
            out.error = "bad embeddings file (expected basalt-vision records of width " + std::to_string(width) + ")";
            return out;
        }
        at += sizeof head;
        Picture p{head[2], head[3], std::vector<float>((size_t) head[1] * (size_t) width)};
        if (file.size() - at < p.rows.size() * 4) return out.error = "short embeddings file", out;
        std::memcpy(p.rows.data(), file.data() + at, p.rows.size() * 4);
        at += p.rows.size() * 4;
        out.all.push_back(std::move(p));
    }
    return out;
}

Placed place_pictures(const std::vector<int32_t>& ids, const std::vector<int64_t>& pads, const Pictures& pictures) {
    Placed out;
    std::vector<vision::MediaGrid> grids;
    for (const Picture& p : pictures.all) grids.push_back({(int64_t) p.nx * p.ny, p.nx, p.ny});
    const std::vector<int64_t> wide(ids.begin(), ids.end());
    std::vector<int64_t> starts;
    out.error = vision::media_runs(wide.data(), (int64_t) wide.size(), pads, grids, starts);
    if (out.error.empty() && !ids.empty() && std::find(pads.begin(), pads.end(), wide.back()) != pads.end())
        out.error = "the prompt cannot end in an image";
    for (size_t i = 0; i < pictures.all.size() && out.error.empty(); ++i) {
        const Picture& p = pictures.all[i];
        const int64_t grid[4] = {wide[(size_t) starts[i]], grids[i].rows, p.nx, p.ny};
        out.images.push_back({starts[i], fnv1a(p.rows.data(), p.rows.size() * 4, fnv1a(grid, sizeof grid))});
        out.overlays.push_back({starts[i], (int) grids[i].rows, p.rows.data(), p.nx});
    }
    return out;
}

std::vector<Overlay> overlays_in(const std::vector<Overlay>& all, int64_t pos, int64_t rows, int width) {
    std::vector<Overlay> in;
    for (const Overlay& o : all) {
        const int64_t a = std::max(o.pos, pos), b = std::min(o.pos + o.rows, pos + rows);
        if (a < b) in.push_back({a - pos, (int) (b - a), o.from + (a - o.pos) * width, o.line});
    }
    return in;
}

}  // namespace basalt::next
