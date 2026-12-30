// src/models/qwen4exp/next/calc/read.hpp - a chunk of a prompt as programs, a layer at a time.
//
// A layer is a program up to its routing, which the host waits for to sort the rows by expert; then its experts, each
// widened to F16 once for all of its rows; then their sum into the streams. The products are plain 16-bit ones over the
// whole chunk, each by one algorithm for every number of rows.
#pragma once

#include "models/qwen4exp/next/calc/expert_rows.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/data/card.hpp"
#include "next/data/engine.hpp"
#include "next/data/program.hpp"
#include "next/data/read.hpp"

#include <string>
#include <vector>

namespace basalt::qwen4exp {

/// A chunk of a group: its rows, its first row's position and place in the group, which set of streams is its own, and where
/// among its rows the running state is kept: what carries it from row to row stops there, the rest takes all rows at once.
struct ChunkAt {
    int rows = 0;
    int64_t pos = 0, row = 0;
    int half = 0;
    std::vector<next::Stretch> stretches{};
};

/// Why chunks cannot run with these weights (empty: they can).
std::string read_refusal(const Spec& s, const Weights& w);

/// A group's inputs for ReadBuffers::tokens and ::step: its `rows` tokens and the one after them (or 0), then the steps.
struct ReadInputs {
    std::vector<int32_t> tokens, step;
};
ReadInputs read_inputs(const Spec& s, const int32_t* tokens, int64_t rows, int32_t next, int64_t pos);

/// The streams of a chunk before the first layer; `pictures`: the rows of it that are not its tokens'.
next::Program embed_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, const std::vector<next::Overlay>& pictures);
/// The n-gram rows [first, first + rows) of a chunk, [rows][width] at `from` in page-locked RAM, into its streams.
next::Program ngram_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, int first, int rows, const float* from);
/// A layer's mixer, its routing (kRouted once ReadExchange::ids has it) and its shared expert. `normed`: the program before
/// left the norm of the layer's first read. What the mixer leaves at the chunk's saves goes there.
next::Program mixer_program(const Card& c, const ReadBuffers& b, const ReadExchange& io, const ChunkAt& at, int layer, bool normed);
/// Where RAM holds rows of the caches: an attention layer's of positions [from, to) between its cache and the whole copy a group
/// reads and writes, to that (`in`) before its first chunk and back after its last. Empty for the other layers.
next::Program cache_rows_program(const Card& c, const ReadBuffers& b, int layer, int64_t from, int64_t to, bool in);
/// The pairs' order from ReadExchange to the card.
next::Program order_program(const Spec& s, const ReadBuffers& b, const ReadExchange& io, int rows);
/// A batch of the routed experts, `blobs` [batch] their addresses.
next::Program batch_program(const Card& c, const ReadBuffers& b, int layer, const std::vector<ExpertRows>& list, const ExpertBatch& batch,
                            const std::vector<uint64_t>& blobs);
/// The layer's update into the streams; `norm_next`: with the norm of the next layer's first read.
next::Program update_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, int layer, bool norm_next);
/// Whether the next layer's norm can go with this one's update: nothing touches the streams between them.
bool norms_next(const Weights& w, int layer);

/// A chunk's streams between the card and RAM, beside the work on the other set of streams.
next::Program rows_in_program(const Spec& s, const ReadBuffers& b, const ChunkAt& at, const float* from);
next::Program rows_out_program(const Spec& s, const ReadBuffers& b, const ChunkAt& at, float* to);

/// Rows [first, first + rows) of a chunk after the last layer into the drafter's cache; their streams are used up.
next::Program draft_rows_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, int first, int rows);

}  // namespace basalt::qwen4exp
