// include/basalt/core/expert_tier_plans.hpp - the expert tiers' calculations: which experts the RAM copy holds and
// where, the resident budget's split, the re-rank's moves, the home regions and the application cache's slots.
// Pure functions over plain data, so each is tested on the CPU with no GPU, file or engine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

namespace detail {

/// Space for one resident expert, including padding before the next registration boundary.
inline uint64_t cache_complement_stride(uint64_t bytes, uint64_t alignment) {
    return bytes + (alignment - bytes % alignment) % alignment;
}

/// Sentinel used by the pure complement planner for a blob that remains in the mmap fallback.
inline constexpr uint64_t kNoCacheComplement = ~uint64_t{0};

/// Build compact offsets for experts absent from both the primary GPU cache and an optional second GPU tier.
/// Kept CPU-only so selection and byte accounting can be tested without initializing a GPU.
bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err);

/// Resolve one blob through the compact copy when present, otherwise preserve its exact mapped-file fallback.
const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback);

/// The resident RAM mode: which GPU-cache slots' experts are kept in RAM too.  The prompt path lends the cache's
/// LAST slots (from `lend_from` on; a short prompt lends only the last few), and a lent slot's expert is streamed
/// from RAM during the prompt and copied back into its slot after it.  `base_bytes` (every expert no slot holds)
/// must fit `budget`; slots are then added from the end down to `lend_from` while they still fit.  Returns the
/// first slot kept in RAM (`slot_bytes.size()` = none), or -1 when `base_bytes` alone exceeds `budget`.
int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from);

/// The resident RAM mode's room after `base_bytes`: the adaptive swaps' free places (`spare_bytes`) are placed first,
/// since without them no swap can run, and the lent slots then fill what is left (choose_resident_keep_from).
/// `spares_fit` says whether the places fit; when they do not, the slots get the whole budget.
int64_t choose_resident_room(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                             int64_t lend_from, uint64_t spare_bytes, bool& spares_fit);

/// A RAM budget's room for the prompt path's lend region and the free places after the complement: the budget itself
/// when it holds every expert of the complement (`complement_bytes`), so nothing is left to the files; otherwise 0,
/// and the budget keeps the hottest experts it holds with no lend region.
uint64_t budget_lend_room(uint64_t budget_bytes, uint64_t complement_bytes);

/// One move of the resident RAM copy's re-rank: `in` (outside the copy) takes `out`'s place in `layer`.
struct RerankMove { int32_t layer, in, out; };
/// The resident RAM copy's re-rank between requests, from the routing counts since the last one (`heat`, n_layers x
/// n_expert).  Per layer, the outside experts `movable` names (whole in the application cache) are paired hottest
/// first with the resident experts `resident` names, coldest first, while the outside one is routed at least
/// kRerankMinUses times and more than kRerankMargin times as often; the moves of all layers in the order of their
/// gain.  The caller applies them in that order until its budget is spent.
constexpr float kRerankMinUses = 2.0f, kRerankMargin = 3.0f;
std::vector<RerankMove> choose_rerank_moves(const std::vector<float>& heat, int64_t n_layers, int64_t n_expert,
                                            const std::function<bool(int64_t, int64_t)>& resident,
                                            const std::function<bool(int64_t, int64_t)>& movable);

/// The adaptive tier swapped `in` into a GPU slot and `out` out of it: `out` takes `in`'s place in the compact copy
/// (the caller copies out's bytes there).  False, and nothing changed, unless `in` is in the copy and `out` is not.
bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out);

/// A RAM region holding experts a shrunken VRAM cache gave up.  Its places live in the offset space after the
/// complement and the top-up region: `[base, base + bytes)`.
struct HomeRegion {
    uint64_t base = 0, bytes = 0;
    void* arena = nullptr;
    const uint8_t* device = nullptr;   ///< the mapped device alias when page-locked through the driver
    uint64_t locked = 0;               ///< bytes held in the working set (a malloc'd region)
    bool pinned = false;
};
/// The region holding the `bytes` at `off`, or -1.
int home_region_find(const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes);
/// Whether any expert's place lies in the region.
bool home_region_used(const HomeRegion& r, const std::vector<uint64_t>& offsets);

/// The application cache's slots for `budget` bytes: one size class per distinct page-rounded blob size, each layer in
/// its blob's class (`layer_class`), and the same number of slots per layer (`per_layer`), so a class holds
/// per_layer times its layers' count (`class_slots`, of `class_bytes` each).  False (outputs cleared) when a blob is
/// empty or the budget does not give every layer a slot.
bool make_direct_cache_plan(const std::vector<uint64_t>& layer_blob_bytes, uint64_t budget, std::vector<int>& layer_class,
                            std::vector<uint64_t>& class_bytes, std::vector<uint64_t>& class_slots, uint64_t& per_layer);

}  // namespace detail

}  // namespace basalt::core
