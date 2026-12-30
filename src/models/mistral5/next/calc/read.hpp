// src/models/mistral5/next/calc/read.hpp - a long prompt read as programs: in groups of chunks, a group block by block.
//
// A group's rows (the residual streams) wait in RAM between the passes; a pass runs one block over all of the group's
// chunks, so the block's layer of experts is copied into the card once for all of them. The DeltaProduct states and the
// caches advance chunk after chunk in every pass, as they do when a prompt is read chunk by chunk.
//
// The routed experts run for runs of chunks: a block's experts read the streams before its mixer, so the pass before
// computes their inputs as each chunk leaves it, and the pass runs a run's experts before the run's first chunk. A chunk of
// a window's rows or fewer runs its experts itself, as a window does.
#pragma once

#include "models/mistral5/next/calc/forward.hpp"
#include "models/mistral5/next/calc/memory.hpp"

#include <vector>

namespace basalt::mistral5 {

/// The card's events. The experts of a read's layer are copied in groups with an event each, from kExpertsIn0 on.
enum Event {
    kStageFork, kStageJoin, kLogOut, kFilled, kRowsIn0, kRowsIn1, kRowsOut0, kRowsOut1, kComputed0, kComputed1, kPassDone,
    kExpertsIn0
};
inline int expert_groups(const Spec& s) { return (s.experts + kReadGroup - 1) / kReadGroup; }
inline int event_count(const Spec& s) { return kExpertsIn0 + expert_groups(s); }

struct Chunk {
    int64_t row = 0;   ///< its first row in the group
    int rows = 0;
    int stop = -1;     ///< the stop it ends at (-1: none)
};
struct ReadGroup {
    int64_t pos = 0, rows = 0;
    std::vector<Chunk> chunks;
};
/// `n` rows at `pos` in groups of up to `chunks` chunks of up to `rows` rows, a chunk ending at each of `stops` (sorted,
/// inside the read).
std::vector<ReadGroup> plan_read(int64_t pos, int64_t n, const std::vector<int64_t>& stops, int rows, int chunks);
/// The rows of RAM the read's widest group takes: a chunk has a whole chunk's room.
int64_t read_ram_rows(const std::vector<ReadGroup>& groups, int rows);

/// The group's inputs as the card reads them: [chunk][io_stride].
std::vector<int32_t> group_inputs(const int32_t* tokens, const ReadGroup& g, int rows);

/// What a read's programs work with beside the card's buffers.
struct ReadPlan {
    const ReadBuffers& b;
    const Scratch& one;              ///< a scratch of one row (the drafter's)
    const Settings& set;
    float* ram = nullptr;            ///< the group's rows between passes, a chunk's at chunk * rows
    std::vector<uint8_t*> stops;     ///< RAM for the running state at each stop, laid out as running_layout says
};

/// A conversation's running state in one piece: the DeltaProduct states, the convolutions' last inputs, the last row's
/// final state (with a drafter).
struct RunningLayout {
    size_t states = 0, tails = 0, last = 0;   ///< bytes of each
    size_t bytes() const { return states + tails + last; }
};
RunningLayout running_layout(const Spec& s, bool drafts);

/// The first block's experts' inputs of every chunk, before the group's first pass (empty when it has no experts).
next::Program first_inputs_program(const Card& c, const ReadPlan& r, const ReadGroup& g, const std::vector<Overlay>& pictures);
/// Block `at` over the group's chunks.
next::Program pass_program(const Card& c, const ReadPlan& r, const ReadGroup& g, size_t at, const std::vector<Overlay>& pictures);
/// The expert layer that block `at` or the first after it reads (-1: none).
int next_expert_layer(const Weights& w, size_t at);

}  // namespace basalt::mistral5
