// src/next/calc/swaps.cpp - see swaps.hpp.
#include "next/calc/swaps.hpp"

#include <algorithm>
#include <tuple>

namespace basalt::next {
namespace {

constexpr float kOften = 1.5f;      // uses above those of the expert it replaces, for an expert used so often
constexpr float kOnce = 1.f;        // for one used less, which come in only as the round has swaps to spare
constexpr float kTwice = 2.f;       // uses an expert needs to come within its layer alone
constexpr size_t kOnceSwaps = 16;   // at most
constexpr int kFarMore = 2;         // times `most`

struct Used {
    float used;
    int32_t place;
    InSlot at;
};
auto order(const Used& u) { return std::tuple(-u.used, u.place, u.at.layer, u.at.expert); }   // the most used first

}  // namespace

std::vector<int32_t> places_in(const Ranked& ranking, int layers, int experts) {
    std::vector<int32_t> at((size_t) layers * (size_t) experts, (int32_t) ranking.size());
    for (size_t i = ranking.size(); i-- > 0;) {
        const auto& [l, e] = ranking[i];
        if (l >= 0 && l < layers && e >= 0 && e < experts) at[(size_t) l * (size_t) experts + (size_t) e] = (int32_t) i;
    }
    return at;
}

SwapRound choose_swaps(const VramTier& t, const std::vector<uint64_t>& layer_bytes, const std::vector<float>& used,
                       const std::vector<int32_t>& places, int most, bool more) {
    struct Alike {
        std::vector<Used> out, in;   // without a slot, and with one
    };
    const bool any_layer = std::equal(layer_bytes.begin() + 1, layer_bytes.begin() + t.live, layer_bytes.begin());
    std::vector<Alike> alike(any_layer ? 1 : (size_t) t.live);
    const float least = any_layer ? kOnce : kTwice;
    const std::vector<uint8_t> held = holds(t);
    for (int l = 0; l < t.live; ++l) {
        Alike& a = alike[any_layer ? 0 : (size_t) l];
        for (int e = 0; e < t.experts; ++e) {
            const size_t i = index_of(t, {l, e, 0});
            if (t.slot_of[i] >= 0) a.in.push_back({used[i], places[i], {l, e, t.slot_of[i]}});
            else if (held[i] == 0 && used[i] >= least) a.out.push_back({used[i], places[i], {l, e, 0}});
        }
    }
    struct Gain {
        float gain;
        Swap swap;
    };
    std::vector<Gain> often, once;
    for (Alike& a : alike) {
        const size_t n = std::min(a.out.size(), a.in.size());
        std::sort(a.out.begin(), a.out.end(), [](const Used& x, const Used& y) { return order(x) < order(y); });
        std::partial_sort(a.in.begin(), a.in.begin() + (ptrdiff_t) n, a.in.end(), [](const Used& x, const Used& y) { return order(y) < order(x); });
        size_t next = 0;
        for (const Used& comes : a.out) {
            if (next == n) break;
            const Used& goes = a.in[next];
            const bool much = comes.used >= kOften;
            if (comes.used < goes.used + (much ? kOften : kOnce)) continue;
            (much ? often : once).push_back({comes.used - goes.used, {{comes.at.layer, comes.at.expert, goes.at.slot}, goes.at}});
            ++next;
        }
    }
    for (auto* const list : {&often, &once}) std::stable_sort(list->begin(), list->end(), [](const Gain& a, const Gain& b) { return a.gain > b.gain; });
    SwapRound r;
    r.more = often.size() >= (size_t) (most * kFarMore);
    often.resize(std::min(often.size(), (size_t) (more ? most * kMoreSwaps : most)));
    const size_t spare = (size_t) most - std::min(often.size(), (size_t) most);
    often.insert(often.end(), once.begin(), once.begin() + (ptrdiff_t) std::min({spare, kOnceSwaps, once.size()}));
    for (const Gain& g : often) r.swaps.push_back(g.swap);
    return r;
}

TierChange swap(VramTier t, const std::vector<Swap>& swaps) {
    TierChange c{std::move(t), {}};
    for (const Swap& s : swaps) c.tier.slot_of[index_of(c.tier, s.out)] = -1, c.fill.push_back(s.in);
    c.tier.filling.insert(c.tier.filling.end(), c.fill.begin(), c.fill.end());
    return c;
}

std::vector<float> counts_after_prompt(std::vector<float> used, const std::vector<uint32_t>& routed, int64_t rows, const VramTier& t) {
    constexpr float kKeep = 0.3f, kAsRows = 64;
    constexpr size_t kMissing = 32;
    if (rows <= 0) return used;
    std::vector<size_t> missing;
    for (size_t i = 0; i < used.size(); ++i) {
        used[i] = used[i] * kKeep + (t.slot_of[i] >= 0 ? kAsRows / (float) rows * (float) routed[i] : 0.f);
        if (t.slot_of[i] < 0 && routed[i] > 0) missing.push_back(i);
    }
    const size_t n = std::min(missing.size(), kMissing);
    std::partial_sort(missing.begin(), missing.begin() + (ptrdiff_t) n, missing.end(),
                      [&](size_t a, size_t b) { return std::tuple(routed[b], a) < std::tuple(routed[a], b); });
    for (size_t j = 0; j < n; ++j) used[missing[j]] += kAsRows / (float) rows * (float) routed[missing[j]];
    return used;
}

}  // namespace basalt::next
