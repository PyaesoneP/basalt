// src/next/calc/vram_tier.cpp - see vram_tier.hpp.
#include "next/calc/vram_tier.hpp"

#include <algorithm>

namespace basalt::next {
namespace {

void append(std::vector<Placed>& to, const std::vector<Placed>& from) { to.insert(to.end(), from.begin(), from.end()); }

/// The experts windows read from slot `from` on, taken out of the tier.
std::vector<Placed> take_from(VramTier& t, int64_t from) {
    std::vector<Placed> out;
    for (size_t i = 0; i < t.slot_of.size(); ++i)
        if (t.slot_of[i] >= from) {
            out.push_back({(int32_t) (i / (size_t) t.experts), (int32_t) (i % (size_t) t.experts), t.slot_of[i]});
            t.slot_of[i] = -1;
        }
    return out;
}

}  // namespace

TierChange open_tier(int layers, int experts, int live, int64_t slots, const Ranked& ranking) {
    TierChange c;
    VramTier& t = c.tier;
    t.layers = layers, t.experts = experts, t.live = live, t.slots = t.most = slots;
    t.slot_of.assign((size_t) layers * (size_t) experts, -1);
    t.taken.assign((size_t) layers, 0);
    std::vector<bool> seen(t.slot_of.size(), false);
    for (const auto& [l, e] : ranking) {
        if ((int64_t) c.fill.size() == slots) break;
        if (l < 0 || l >= live || e < 0 || e >= experts || seen[(size_t) l * (size_t) experts + (size_t) e]) continue;
        seen[(size_t) l * (size_t) experts + (size_t) e] = true;
        c.fill.push_back({l, e, (int32_t) c.fill.size()});
    }
    t.filling = c.fill;
    return c;
}

VramTier landed(VramTier t) {
    for (const Placed& p : t.filling) t.slot_of[index_of(t, p)] = p.slot;
    t.filling.clear();
    return t;
}

VramTier lend(VramTier t, int n) {
    append(t.lent, take_from(t, t.slots - n));
    return t;
}

TierChange take_back(VramTier t) {
    TierChange c{std::move(t), {}};
    c.fill = std::move(c.tier.lent);
    c.tier.lent.clear();
    append(c.tier.filling, c.fill);
    return c;
}

TierChange resize(VramTier t, int64_t slots) {
    TierChange c{std::move(t), {}};
    c.tier.slots = slots;
    append(c.tier.away, take_from(c.tier, slots));
    std::vector<Placed> still;
    for (const Placed& p : c.tier.away) (p.slot < slots ? c.fill : still).push_back(p);
    c.tier.away = std::move(still);
    append(c.tier.filling, c.fill);
    return c;
}

TierChange admit(VramTier t, const std::vector<int32_t>& routed, int most) {
    TierChange c{std::move(t), {}};
    VramTier& to = c.tier;
    const int64_t share = to.most / std::max(to.layers, 1);
    const auto named = [](const std::vector<Placed>& in, int layer, int expert) {
        return std::any_of(in.begin(), in.end(), [&](const Placed& p) { return p.layer == layer && p.expert == expert; });
    };
    for (const int32_t i : routed) {
        if ((int) c.fill.size() == most) break;
        const int layer = i / to.experts, expert = i % to.experts;
        const int64_t mine = layer + 1 == to.layers ? to.most - share * layer : share;
        if (to.slot_of[(size_t) i] >= 0 || to.taken[(size_t) layer] >= mine) continue;
        if (named(to.lent, layer, expert) || named(to.away, layer, expert) || named(to.filling, layer, expert)) continue;
        const Placed p{layer, expert, (int32_t) (share * layer + to.taken[(size_t) layer]++)};
        if (p.slot >= to.slots) {
            to.away.push_back(p);
            continue;
        }
        c.fill.push_back(p);
        to.filling.push_back(p);
    }
    return c;
}

std::vector<unsigned long long> addresses(const VramTier& t, uint64_t base, uint64_t stride) {
    std::vector<unsigned long long> at(t.slot_of.size(), 0);
    for (size_t i = 0; i < at.size(); ++i)
        if (t.slot_of[i] >= 0) at[i] = base + (uint64_t) t.slot_of[i] * stride;
    return at;
}

bool some_off(const VramTier& t) {
    return std::any_of(t.slot_of.begin(), t.slot_of.begin() + (ptrdiff_t) t.live * t.experts, [](int32_t s) { return s < 0; });
}

std::vector<uint8_t> holds(const VramTier& t) {
    std::vector<uint8_t> in(t.slot_of.size(), 0);
    for (size_t i = 0; i < in.size(); ++i) in[i] = t.slot_of[i] >= 0;
    for (const auto* some : {&t.lent, &t.away, &t.filling})
        for (const Placed& p : *some) in[index_of(t, p)] = 1;
    return in;
}

}  // namespace basalt::next
