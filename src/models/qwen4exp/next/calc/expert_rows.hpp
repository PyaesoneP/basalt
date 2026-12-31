// src/models/qwen4exp/next/calc/expert_rows.hpp - a chunk's (row, expert) pairs by expert.
#pragma once

#include "models/qwen4exp/next/data/spec.hpp"

#include <cstdint>
#include <vector>

namespace basalt::qwen4exp {

/// An expert's pairs among those of a chunk, the experts in the order of their ids.
struct ExpertRows {
    int expert = 0, first = 0, count = 0;
};
/// The list as the card's kernels take it: first_pair [list + 1] where each expert's pairs start, blob_at [list] `blobs`.
void write_list(const std::vector<ExpertRows>& list, const std::vector<uint64_t>& blobs, int32_t* first_pair, unsigned long long* blob_at);
/// Experts whose launches go out at once.
constexpr int kExpertsTogether = 16;
/// Experts [first, last) of such a list that run together, with `pairs` pairs from `first_pair` on.
struct ExpertBatch {
    size_t first = 0, last = 0;
    int first_pair = 0, pairs = 0;
    int64_t from = 0, upto = 0;   ///< the ring's entries from its first to its last (none: both 0)
};

/// The experts that `ids` [rows][used] names. pair_at [rows][used]: the place of each pair; row_of [rows * used]: the row of
/// the pair in each place. Empty when an id is not an expert's.
std::vector<ExpertRows> rows_by_expert(const int32_t* ids, int rows, int used, int experts, int32_t* pair_at, int32_t* row_of);
/// The list in batches of at most `pairs` pairs (no expert has more) and `experts` experts, whose entries lie within `span`.
/// entry [list]: an expert's in the ring, in their order (-1: it is not in there).
std::vector<ExpertBatch> expert_batches(const std::vector<ExpertRows>& list, const std::vector<int64_t>& entry, int pairs, int experts, int64_t span);

/// Whether a chunk's experts run on the FP4 tensor cores as they are in the pack; the others are widened to 16 bits.
bool on_fp4_cores(const Spec& s);

}  // namespace basalt::qwen4exp
