// src/core/expert_tier_plans.cpp - the expert tiers' calculations (see the header).
#include "basalt/core/expert_tier_plans.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

namespace detail {

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t choose_resident_room(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                             int64_t lend_from, uint64_t spare_bytes, bool& spares_fit) {
    spares_fit = spare_bytes > 0 && base_bytes <= budget && spare_bytes <= budget - base_bytes;
    return choose_resident_keep_from(slot_bytes, base_bytes, spares_fit ? budget - spare_bytes : budget, lend_from);
}

uint64_t budget_lend_room(uint64_t budget_bytes, uint64_t complement_bytes) {
    return budget_bytes > 0 && budget_bytes >= complement_bytes ? budget_bytes : 0;
}

std::vector<RerankMove> choose_rerank_moves(const std::vector<float>& heat, int64_t n_layers, int64_t n_expert,
                                            const std::function<bool(int64_t, int64_t)>& resident,
                                            const std::function<bool(int64_t, int64_t)>& movable) {
    std::vector<std::pair<float, RerankMove>> gains;
    if (heat.size() != (size_t) (n_layers * n_expert)) return {};
    std::vector<std::pair<float, int32_t>> outside, inside;
    for (int64_t l = 0; l < n_layers; ++l) {
        outside.clear();
        inside.clear();
        for (int64_t e = 0; e < n_expert; ++e) {
            const float c = heat[(size_t) (l * n_expert + e)];
            if (resident(l, e)) inside.emplace_back(c, (int32_t) e);
            else if (c >= kRerankMinUses && movable(l, e)) outside.emplace_back(c, (int32_t) e);
        }
        std::sort(outside.begin(), outside.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::sort(inside.begin(), inside.end(), [](const auto& a, const auto& b) { return a.first < b.first || (a.first == b.first && a.second < b.second); });
        for (size_t j = 0; j < outside.size() && j < inside.size() && outside[j].first > kRerankMargin * inside[j].first; ++j)
            gains.push_back({outside[j].first - inside[j].first, {(int32_t) l, outside[j].second, inside[j].second}});
    }
    std::stable_sort(gains.begin(), gains.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<RerankMove> moves;
    moves.reserve(gains.size());
    for (const auto& g : gains) moves.push_back(g.second);
    return moves;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

int home_region_find(const std::vector<HomeRegion>& regions, uint64_t off, uint64_t bytes) {
    for (size_t i = 0; i < regions.size(); ++i) {
        const HomeRegion& r = regions[i];
        if (off >= r.base && off - r.base <= r.bytes && bytes <= r.bytes - (off - r.base)) return (int) i;
    }
    return -1;
}

bool home_region_used(const HomeRegion& r, const std::vector<uint64_t>& offsets) {
    for (const uint64_t o : offsets)
        if (o != kNoCacheComplement && o >= r.base && o - r.base < r.bytes) return true;
    return false;
}

bool make_direct_cache_plan(const std::vector<uint64_t>& layer_blob_bytes, uint64_t budget, std::vector<int>& layer_class,
                            std::vector<uint64_t>& class_bytes, std::vector<uint64_t>& class_slots, uint64_t& per_layer) {
    layer_class.assign(layer_blob_bytes.size(), 0);
    class_bytes.clear();
    class_slots.clear();
    per_layer = 0;
    std::vector<uint64_t> class_layers;
    uint64_t one_each = 0;   // one slot for every layer
    bool empty_blob = layer_blob_bytes.empty();
    for (size_t l = 0; l < layer_blob_bytes.size() && !empty_blob; ++l) {
        const uint64_t b = (layer_blob_bytes[l] + 4095) & ~4095ull;
        if (b == 0) {
            empty_blob = true;
            break;
        }
        size_t c = 0;
        while (c < class_bytes.size() && class_bytes[c] != b) ++c;
        if (c == class_bytes.size()) {
            class_bytes.push_back(b);
            class_layers.push_back(0);
        }
        ++class_layers[c];
        layer_class[l] = (int) c;
        one_each += b;
    }
    if (empty_blob || budget / one_each == 0) {
        layer_class.clear();
        class_bytes.clear();
        return false;
    }
    per_layer = budget / one_each;
    for (const uint64_t n : class_layers) class_slots.push_back(per_layer * n);
    return true;
}

}  // namespace detail

}  // namespace basalt::core
