// src/next/calc/vram_tier.cpp - see vram_tier.hpp.
#include "next/calc/vram_tier.hpp"

#include "next/calc/memory.hpp"

#include <algorithm>

namespace basalt::next {
namespace {

void append(std::vector<InSlot>& to, const std::vector<InSlot>& from) { to.insert(to.end(), from.begin(), from.end()); }

/// The experts windows read from slot `from` on, taken out of the tier.
std::vector<InSlot> take_from(VramTier& t, int64_t from) {
    std::vector<InSlot> out;
    for (size_t i = 0; i < t.slot_of.size(); ++i)
        if (t.slot_of[i] >= from) {
            out.push_back({(int32_t) (i / (size_t) t.experts), (int32_t) (i % (size_t) t.experts), t.slot_of[i]});
            t.slot_of[i] = -1;
        }
    return out;
}

/// The ranking's experts of live layers, once each, `most` of them at most.
Ranked first_live(const Ranked& ranking, int experts, int live, int64_t most) {
    Ranked out;
    std::vector<bool> seen((size_t) live * (size_t) experts, false);
    for (const auto& [l, e] : ranking) {
        if ((int64_t) out.size() == most) break;
        if (l < 0 || l >= live || e < 0 || e >= experts || seen[(size_t) l * (size_t) experts + (size_t) e]) continue;
        seen[(size_t) l * (size_t) experts + (size_t) e] = true;
        out.push_back({l, e});
    }
    return out;
}

}  // namespace

std::vector<uint64_t> even_slots(int64_t n, uint64_t bytes) {
    std::vector<uint64_t> at((size_t) n + 1);
    for (size_t i = 0; i < at.size(); ++i) at[i] = i * round_up(bytes, kAlign);
    return at;
}

std::vector<uint64_t> ranked_slots(const Ranked& ranking, const std::vector<uint64_t>& layer_bytes, int experts, int live, uint64_t room, int64_t most) {
    std::vector<uint64_t> at{0};
    for (const auto& [l, e] : first_live(ranking, experts, live, most)) {
        const uint64_t end = at.back() + round_up(layer_bytes[(size_t) l], kAlign);
        if (end > room) break;
        at.push_back(end);
    }
    return at;
}

int64_t slots_within(const std::vector<uint64_t>& at, uint64_t room) {
    return std::upper_bound(at.begin() + 1, at.end(), room) - (at.begin() + 1);
}

int64_t slots_from_end(const VramTier& t, uint64_t bytes) {
    int64_t first = t.slots - 1;
    while (first > 0 && t.at[(size_t) t.slots] - t.at[(size_t) first] < bytes) --first;
    return t.slots - first;
}

TierChange open_tier(int layers, int experts, int live, std::vector<uint64_t> at, const Ranked& ranking) {
    TierChange c;
    VramTier& t = c.tier;
    t.layers = layers, t.experts = experts, t.live = live, t.slots = t.most = (int64_t) at.size() - 1;
    t.at = std::move(at);
    t.slot_of.assign((size_t) layers * (size_t) experts, -1);
    t.taken.assign((size_t) layers, 0);
    for (const auto& [l, e] : first_live(ranking, experts, live, t.slots)) c.fill.push_back({l, e, (int32_t) c.fill.size()});
    t.filling = c.fill;
    return c;
}

VramTier landed(VramTier t) {
    for (const InSlot& p : t.filling) t.slot_of[index_of(t, p)] = p.slot;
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
    std::vector<InSlot> still;
    for (const InSlot& p : c.tier.away) (p.slot < slots ? c.fill : still).push_back(p);
    c.tier.away = std::move(still);
    append(c.tier.filling, c.fill);
    return c;
}

TierChange admit(VramTier t, const std::vector<int32_t>& routed, int most) {
    TierChange c{std::move(t), {}};
    VramTier& to = c.tier;
    const int64_t share = to.most / std::max(to.layers, 1);
    const auto named = [](const std::vector<InSlot>& in, int layer, int expert) {
        return std::any_of(in.begin(), in.end(), [&](const InSlot& p) { return p.layer == layer && p.expert == expert; });
    };
    for (const int32_t i : routed) {
        if ((int) c.fill.size() == most) break;
        const int layer = i / to.experts, expert = i % to.experts;
        const int64_t mine = layer + 1 == to.layers ? to.most - share * layer : share;
        if (to.slot_of[(size_t) i] >= 0 || to.taken[(size_t) layer] >= mine) continue;
        if (named(to.lent, layer, expert) || named(to.away, layer, expert) || named(to.filling, layer, expert)) continue;
        const InSlot p{layer, expert, (int32_t) (share * layer + to.taken[(size_t) layer]++)};
        if (p.slot >= to.slots) {
            to.away.push_back(p);
            continue;
        }
        c.fill.push_back(p);
        to.filling.push_back(p);
    }
    return c;
}

std::vector<unsigned long long> addresses(const VramTier& t, uint64_t base) {
    std::vector<unsigned long long> at(t.slot_of.size(), 0);
    for (size_t i = 0; i < at.size(); ++i)
        if (t.slot_of[i] >= 0) at[i] = base + t.at[(size_t) t.slot_of[i]];
    return at;
}

bool some_off(const VramTier& t) {
    return std::any_of(t.slot_of.begin(), t.slot_of.begin() + (ptrdiff_t) t.live * t.experts, [](int32_t s) { return s < 0; });
}

std::vector<uint8_t> holds(const VramTier& t) {
    std::vector<uint8_t> in(t.slot_of.size(), 0);
    for (size_t i = 0; i < in.size(); ++i) in[i] = t.slot_of[i] >= 0;
    for (const auto* some : {&t.lent, &t.away, &t.filling})
        for (const InSlot& p : *some) in[index_of(t, p)] = 1;
    return in;
}

uint64_t room_leaving(uint64_t leave, uint64_t free, uint64_t tier, uint64_t caches, uint64_t least, uint64_t most) {
    const uint64_t left = tier + free > leave ? tier + free - leave : 0;
    return std::min(std::max(left, least) + caches, most);
}

}  // namespace basalt::next
