// src/models/qwen4exp/next/calc/memory.hpp - the card's memory beside the weights, laid out one buffer after another.
#pragma once

#include "models/qwen4exp/next/data/buffers.hpp"
#include "models/qwen4exp/next/data/settings.hpp"
#include "next/data/memory.hpp"

#include <vector>

namespace basalt::qwen4exp {

/// The attention kernels' shapes for this model.
bk::QsaShapes attention_shapes(const Spec& s);
constexpr int kDraftColumns = 8;   ///< streams of its input rows a product of the drafter takes at once
/// The integers of DraftScratch::io.
int64_t draft_inputs_size(const Spec& s, const Settings& set);
/// The positions a context's caches have: whole pages.
int64_t cache_cells(const Spec& s, const Settings& set);

Scratch lay_scratch(const Spec& s, const Settings& set, next::Cursor& c);
/// The buffers of windows and of the conversation; the caches' arrays are bound by bind_caches.
struct Work {
    Scratch window;
    DraftScratch draft;
    Records records;
    State state;
};
Work lay_work(const Spec& s, const Settings& set, next::Cursor& c);

/// The experts' tables on the card; `staging`: slots for experts copied from RAM through a window (0: none).
ExpertTables lay_tables(const Spec& s, const Settings& set, int64_t slots, int staging, next::Cursor& c);
/// What windows and the CPU hand each other, in mapped RAM.
Exchange lay_exchange(const Spec& s, const Settings& set, next::Cursor& mapped);
/// A chunk's buffers for groups of up to `group` rows, with two sets of streams for groups of several chunks.
ReadBuffers lay_read(const Spec& s, const Settings& set, int rows, int64_t group, bool several, next::Cursor& c);
ReadExchange lay_read_exchange(const Spec& s, int rows, next::Cursor& mapped);
constexpr int kSelectRows = 256;                       ///< queries whose cells are chosen together
constexpr uint64_t kProductWork = 32 * next::kMiB;     ///< cuBLAS's own memory
/// The scratch floats and F16 values a row of the n-gram rows' join takes.
inline uint64_t ngram_row_bytes(const Spec& s) { return (uint64_t) (3 * s.hyper() + s.width + kStreams) * 4 + (uint64_t) s.width * 2; }

/// Where a layer's input rows are in 8-bit blocks, in an exchange for windows of up to `most_rows`.
uint8_t* blocks_of_inputs(const Spec& s, const Exchange& io, int most_rows, int layer);

/// The bytes of the card the VRAM tier leaves free: the reserve, the recorded programs, and what the card's page tables take
/// for a RAM copy of `ram_copy` bytes it reads.
uint64_t beside_tier(const Settings& set, uint64_t ram_copy);

/// The caches' arrays that grow with the positions: the bytes a page of each takes, the bytes past the last page, and the
/// positions it has on the card. Every attention layer's come first, then the drafter's, then the rotary table's two.
struct GrowingArrays {
    std::vector<uint64_t> page, past;
    std::vector<int64_t> on_card;
};
/// Whether the attention rows of some positions are kept in RAM.
inline bool splits_kv(const Settings& set) { return set.kv_on_card < set.context; }
GrowingArrays cache_arrays(const Spec& s, const Settings& set);
/// The state with its caches at the arrays' addresses, in cache_arrays' order.
State bind_caches(State st, const Settings& set, const std::vector<uint8_t*>& at);

}  // namespace basalt::qwen4exp
