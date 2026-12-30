// basalt/vision/mrope_positions.hpp - where a prompt's pictures are, and its 3-D rotary positions with them (Qwen3-VL's
// get_rope_index).
//
// Text takes the running position on all three axes (t, h, w). A picture's pad tokens take its grid of merged
// tokens: row y, column x at t = p, h = p + y, w = p + x, and the text after it continues at p + max(nx, ny). A video
// is split into its two-frame groups, each a grid of its own between its timestamp text, so a picture's pad and a
// video group's pad follow one rule.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::vision {

struct MediaGrid {
    int64_t rows = 0, nx = 0, ny = 0;   ///< merged tokens, nx * ny of them
};

/// Fills `runs` with each grid's first cell in the `n` tokens of `ids`. Each of `grids`, in order, takes the next `rows`
/// of the ids in `pads`: two pictures may touch, with no other token between them. Returns "" or what does not match (fewer
/// pads than a grid's rows, more pictures than grids or fewer).
std::string media_runs(const int64_t* ids, int64_t n, const std::vector<int64_t>& pads, const std::vector<MediaGrid>& grids,
                       std::vector<int64_t>& runs);

/// The positions of `cells` cells (each t, h, w) where `grids` lie from the cells `runs` on.
std::vector<int32_t> mrope_table(const std::vector<int64_t>& runs, const std::vector<MediaGrid>& grids, int64_t cells);

/// Fills `pos` (`cells` x 3: t, h, w) for the first `n` tokens of `ids` and the `cells - n` positions after them, and
/// `runs` as media_runs does. Returns "" or what does not match (media_runs', or a prompt ending in a picture).
std::string mrope_positions(const int64_t* ids, int64_t n, const std::vector<int64_t>& pads, const std::vector<MediaGrid>& grids,
                            int64_t cells, int32_t* pos, std::vector<int64_t>& runs);

}  // namespace basalt::vision
