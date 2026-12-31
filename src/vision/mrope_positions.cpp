// src/vision/mrope_positions.cpp - see basalt/vision/mrope_positions.hpp.
#include "basalt/vision/mrope_positions.hpp"

#include <algorithm>

namespace basalt::vision {

namespace {
bool is_pad(const std::vector<int64_t>& pads, int64_t id) { return std::find(pads.begin(), pads.end(), id) != pads.end(); }
}  // namespace

std::string media_runs(const int64_t* ids, int64_t n, const std::vector<int64_t>& pads, const std::vector<MediaGrid>& grids,
                       std::vector<int64_t>& runs) {
    runs.clear();
    for (int64_t i = 0; i < n;) {
        if (!is_pad(pads, ids[i])) { ++i; continue; }
        if (runs.size() == grids.size()) return "the prompt has more images than the embeddings file";
        const int64_t rows = grids[runs.size()].rows;
        for (int64_t j = 0; j < rows; ++j)
            if (i + j >= n || !is_pad(pads, ids[i + j]))
                return "image " + std::to_string(runs.size() + 1) + " has " + std::to_string((long long) rows) + " rows but fewer pad tokens";
        runs.push_back(i);
        i += rows;
    }
    return runs.size() == grids.size() ? "" : "the embeddings file has more images than the prompt";
}

std::vector<int32_t> mrope_table(const std::vector<int64_t>& runs, const std::vector<MediaGrid>& grids, int64_t cells) {
    std::vector<int32_t> pos((size_t) cells * 3);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        pos[(size_t) c * 3] = (int32_t) t;
        pos[(size_t) c * 3 + 1] = (int32_t) h;
        pos[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0;
    for (size_t k = 0; k < grids.size(); ++k) {
        for (; i < runs[k]; ++i, ++p) put(i, p, p, p);
        const MediaGrid& m = grids[k];
        for (int64_t j = 0; j < m.rows; ++j) put(i + j, p, p + j / m.nx, p + j % m.nx);
        i += m.rows;
        p += std::max(m.nx, m.ny);
    }
    for (; i < cells; ++i, ++p) put(i, p, p, p);
    return pos;
}

std::string mrope_positions(const int64_t* ids, int64_t n, const std::vector<int64_t>& pads, const std::vector<MediaGrid>& grids,
                            int64_t cells, int32_t* pos, std::vector<int64_t>& runs) {
    if (std::string err = media_runs(ids, n, pads, grids, runs); !err.empty()) return err;
    if (n > 0 && is_pad(pads, ids[n - 1])) return "the prompt cannot end in an image";
    const std::vector<int32_t> table = mrope_table(runs, grids, cells);
    std::copy(table.begin(), table.end(), pos);
    return "";
}

}  // namespace basalt::vision
