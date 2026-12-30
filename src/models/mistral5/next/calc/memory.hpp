// src/models/mistral5/next/calc/memory.hpp - the card's working memory laid out, and what a start puts where.
#pragma once

#include "models/mistral5/next/data/plan.hpp"
#include "models/mistral5/next/data/weights.hpp"
#include "next/data/memory.hpp"

namespace basalt::mistral5 {

constexpr int kReadGroup = 64;       ///< experts whose copies share an event
constexpr int kRunRows = 4096;       ///< prompt rows whose routed experts run together (whole chunks, one at least)
constexpr int kPiece = 4096;         ///< (row, expert) pairs whose hidden rows the card holds at once
constexpr int64_t kReadPast = 4096;  ///< bytes the experts' product loads past the last blob

/// A window's scratch, the conversation's and the drafter's, from `c`. The indexer keys and the attention rows past
/// `kv_on_card` have ranges of their own.
struct Work {
    Scratch window;
    State state;
    DraftState draft;
};
Work lay_work(const Spec& s, const Weights& w, const Settings& set, next::Cursor& c);
ReadBuffers lay_read(const Spec& s, const Weights& w, const Settings& set, next::Cursor& c);
/// The experts' tables on the card; the staged share's when it has slots.
ExpertTables lay_tables(const Spec& s, int staging_slots, next::Cursor& c);
/// The mapped words and rows the card and the CPU exchange, into `t`.
void lay_exchange(const Spec& s, ExpertTables& t, next::Cursor& mapped);

/// Whether the attention rows of some positions are kept in RAM.
inline bool splits_kv(const Settings& set) { return set.kv_on_card < set.context; }
/// Attention layers with caches, the drafter's last.
inline int cache_count(const Spec& s, const Settings& set) { return s.attn_layers + (set.drafts > 0 ? 1 : 0); }
/// One position's indexer keys over all the caches.
inline uint64_t index_row_bytes(const Spec& s, const Settings& set) { return (uint64_t) cache_count(s, set) * kIdxRowBytes; }
/// A blob's room in VRAM.
inline int64_t slot_stride(const Spec& s) { return (int64_t) ((s.blob_bytes + 255) / 256 * 256); }

/// The experts a window stages a layer at most, where staging is on.
int staging_slots(const Spec& s);

/// The fixed memory beside the weights in `free` bytes of the card.
MemoryPlan plan_memory(const Spec& s, const Weights& w, const Settings& set, bool have_profile, uint64_t free);

/// The slots in `room` bytes backed `granule` bytes at a time, and those left once `elastic` of them are given up.
TierPlan plan_tier(const Spec& s, const Settings& set, uint64_t room, uint64_t elastic, uint64_t granule);
/// The whole slots that `room` bytes hold.
int64_t slots_in(const Spec& s, uint64_t room, uint64_t granule);

/// The positions backed for a conversation at `pos`: steps of a fixed size, with room for the windows ahead.
int64_t cells_for(int64_t pos, int64_t context);
/// The positions from `pos` on that run at the backing of `pos`, so at one expert placement however windows are cut.
int64_t room_from(int64_t pos, int64_t context);
/// The bound on the keys a row at `last` reads, one of few so that few graphs are recorded.
int64_t keys_bound(int64_t last, int64_t context);

}  // namespace basalt::mistral5
