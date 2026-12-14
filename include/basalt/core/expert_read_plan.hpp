// include/basalt/core/expert_read_plan.hpp - how an expert's bytes are read from its file: calculations only.
//
// Pure functions over plain data (no file, thread or lock), so the batch read, the read-ahead and the staging pool
// make the same choices from one place, and each is tested on the CPU.
#pragma once

#include "basalt/core/file_piece.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core {

/// Unbuffered chunks one expert's span is read in by the batch read.
inline constexpr uint64_t kDirectChunks = 3;
/// A read-ahead chunk: a needed read waits behind no more.
inline constexpr uint64_t kAheadChunk = 512u << 10;
/// A staging slot is reused only once this many generations (layer changes) have passed since it was asked for.
inline constexpr uint64_t kStageAge = 3;

/// One slot of the staging pool or the application cache: the blob it holds (`key` = layer x n_expert + expert, -1
/// none), the generation it was last asked for, its place in its size class's LRU list, and whether a read-ahead
/// filled it and no batch has asked for it yet.
struct StageSlot {
    uint8_t* data = nullptr;
    int64_t key = -1;
    uint64_t gen = 0;
    int prev = -1, next = -1;
    int cls = 0;
    bool ahead = false;
};

/// Whether the blob's three pieces lie in one file that has an unbuffered descriptor: then they are read as one
/// aligned span, unbuffered, and scattered into the blob.
bool direct_span(const FilePiece (&p)[3]);

/// A span of a file cut into chunks: [alo, ahi) page-aligned, each chunk [a, min(ahi, a + per)) for a = alo, alo +
/// per, ...
struct ChunkPlan {
    uint64_t alo = 0, ahi = 0, per = 0;
    int count() const;
};
/// The pieces' page-aligned span in `parts` page-rounded chunks.
ChunkPlan chunks_of(const FilePiece (&p)[3], uint64_t parts);
/// The pieces' page-aligned span in chunks of about `chunk` bytes (at least one).
ChunkPlan chunks_near(const FilePiece (&p)[3], uint64_t chunk);

/// Whether a queued read-ahead of `key` (layer x n_expert + expert, -1 none) is no use once a batch of `layer` routes
/// `experts`: a blob of an earlier layer, or of this one that the batch does not name.  A later layer's is still a
/// prediction.
bool ahead_stale(int64_t key, int64_t n_expert, int64_t layer, const int32_t* experts, int n);

/// The staging slot to fill at generation `gen`: the one asked for longest ago among those no blob is needed from any
/// more (`kStageAge` generations old), or `slots.size()` when none is (a new slot is added).
size_t stage_victim(const std::vector<StageSlot>& slots, uint64_t gen);

}  // namespace basalt::core
