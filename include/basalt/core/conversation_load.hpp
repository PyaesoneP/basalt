// include/basalt/core/conversation_load.hpp - what a load of a stored conversation reads (inside core only).
//
// ConversationStore::load is an action in three steps:
//   view       the entry's tables and tokens, copied under the store's lock (LoadView), so nothing after holds it;
//   plan       these calculations: from the tables and the match, which state and K/V bytes go where, or the first
//              thing wrong with them - no files, no lock, no store;
//   read       the files opened and checked in order, the planned parts read and hashed, the image put together.
// A failure in the read drops the entry (and a part file that did not check out) under the lock again.
#pragma once

#include "basalt/core/conversation_container.hpp"
#include "basalt/core/conversation_store.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

// a stored entry as a load reads it, copied under the store's lock
struct ConversationStore::LoadView {
    std::shared_ptr<const SavedConversation> queued;   ///< the image itself while it waits to be written, else null
    std::string name;
    conversation_file::Header head{};
    std::vector<conversation_file::Section> table;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<int64_t> checks;
    std::vector<uint64_t> check_keys, blocks;
    std::vector<uint8_t> sources;
};

namespace conversation_load {

// What a cut at `tokens` reads: the state there (a checkpoint's ordinal, else -1: the stored live state), the
// K/V up to it and the chain's root (the shortest checkpoint, the end of the system prompt in practice: a new chat or
// an edited history goes on from it).  The checkpoints between stay on disk for the prompts that match them.
struct Cut {
    int live = -1;
    int root = -1;
};
Cut plan_cut(const std::vector<int64_t>& checks, int64_t tokens);

// bytes of a K/V buffer for `cells` cells (data and scales scale with the cells; pooled rows with the stored row width)
uint64_t kv_part_bytes(uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows, int64_t cells,
                       int64_t rows);

using conversation_file::Rate;

// one K/V layer as a load at the match reads it
struct KvLayer {
    ConversationKv shape;               ///< format, dims, and the cells and pooled rows up to the match; no bytes
    Rate rate;
    std::array<uint64_t, 5> want{};     ///< bytes of k, v, their scales and the pooled rows up to the match
};

// The K/V layers of conversation file `h` (its section `table`) cut at `tokens`, `row_cells` cells a pooled row and
// the file's own tail from cell `tail_from`.  Null, or the first thing wrong with them (the reason a load fails).
const char* kv_layers(const std::vector<conversation_file::Section>& table, const conversation_file::Header& h,
                      int64_t tokens, int64_t row_cells, int64_t tail_from, std::vector<KvLayer>& out);

// how many of the `n_blocks` block files a load reads: those the match reaches into (cells, or the pooled row past
// the last whole one); the rest lie past every layer's end
int64_t blocks_needed(const std::vector<KvLayer>& layers, int64_t n_blocks, int64_t block_cells, int64_t row_cells);

// the bytes a block file's section of `kind` (0..3 per cell, 4 pooled rows) holds for a layer of `rate`; false on
// overflow
bool block_section_bytes(const Rate& rate, int kind, int64_t block_cells, int64_t row_cells, uint64_t& out);

// A section's part of one destination buffer: the section starts at unit `from_unit` of it (cells, or pooled rows)
// and gives units up to `to_unit`, `unit` bytes each.  `out`: where in the destination and how many bytes (none when
// the range is empty).  `covered`: the destination's bytes taken so far, `total` its size.  False when the section is
// short or the destination would be overrun.
struct Take {
    uint64_t base = 0, need = 0, covered = 0;
};
bool plan_take(uint64_t unit, int64_t from_unit, int64_t to_unit, uint64_t section_bytes, uint64_t total,
               uint64_t covered, Take& out);

// The image `src` (still queued, in RAM) cut at `tokens`, into `img` (its live tokens and pictures set): the state
// there, the root and that state once more as a checkpoint, the K/V up to it.  False with `error` when `src` has no
// state at `tokens` or its K/V is shorter.
bool cut_queued(const SavedConversation& src, int64_t tokens, int64_t row_cells, SavedConversation& img,
                std::string& error);

// The checkpoints a load from the files gives `img` (its live state read): `root` when the cut has one, and the live
// state once more when it is a checkpoint, each with what took it (`sources`, by ordinal).
void cut_checkpoints(SavedConversation& img, ConversationCheckpoint&& root, const Cut& cut,
                     const std::vector<uint8_t>& sources);

}  // namespace conversation_load
}  // namespace basalt::core
