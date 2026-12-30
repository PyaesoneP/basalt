// tests/next/vram_tier_test.cpp - the VRAM tier through random changes: every expert has at most one slot, every slot at
// most one expert, and what a prompt borrows or a smaller tier drops comes back to the slot it had.
#include "next/calc/vram_tier.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <set>

using namespace basalt::next;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok && ++failures <= 20) std::printf("FAIL %s\n", what);
}

/// Every (expert, slot) of the tier wherever it is listed.
std::map<size_t, int32_t> all_of(const VramTier& t) {
    std::map<size_t, int32_t> at;
    std::set<int32_t> slots;
    const auto put = [&](size_t i, int32_t slot) {
        check(at.emplace(i, slot).second, "an expert has one slot");
        check(slots.insert(slot).second && slot < t.most, "a slot has one expert");
    };
    for (size_t i = 0; i < t.slot_of.size(); ++i)
        if (t.slot_of[i] >= 0) {
            put(i, t.slot_of[i]);
            check(t.slot_of[i] < t.slots, "windows read backed slots only");
        }
    for (const auto* some : {&t.lent, &t.away, &t.filling})
        for (const InSlot& p : *some) put(index_of(t, p), p.slot);
    for (const InSlot& p : t.away) check(p.slot >= t.slots, "an expert away has a slot without memory");
    return at;
}

void ranked() {
    const TierChange c = open_tier(3, 4, 2, even_slots(5, 200), {{0, 3}, {2, 0}, {1, 1}, {0, 3}, {1, 9}, {0, 0}, {1, 2}, {1, 3}, {0, 1}});
    std::vector<std::pair<int, int>> got;
    for (const InSlot& p : c.fill) got.push_back({p.layer, p.expert});
    check(got == std::vector<std::pair<int, int>>{{0, 3}, {1, 1}, {0, 0}, {1, 2}, {1, 3}}, "the ranking's live experts, once each");
    const VramTier t = landed(c.tier);
    check(some_off(t), "two live experts have no slot");
    const auto at = addresses(t, 4096);
    check(at[3] == 4096 && at[5] == 4096 + 256 && at[1] == 0 && at[8] == 0, "the addresses of the slots");
    check(!some_off(landed(open_tier(3, 4, 1, even_slots(4, 256), {{0, 0}, {0, 1}, {0, 2}, {0, 3}}).tier)), "every live expert has a slot");
}

/// Slots of the ranked experts' own sizes.
void sized() {
    const Ranked ranking{{1, 0}, {0, 2}, {9, 0}, {1, 0}, {0, 1}, {1, 3}};
    const std::vector<uint64_t> bytes{300, 1000};
    const auto at = ranked_slots(ranking, bytes, 4, 2, 1 << 20, 100);
    check(at == std::vector<uint64_t>{0, 1024, 1536, 2048, 3072}, "a slot for each ranked expert, on the grid");
    check(ranked_slots(ranking, bytes, 4, 2, 3071, 100).size() == 4 && ranked_slots(ranking, bytes, 4, 2, 1 << 20, 2).size() == 3, "within the room and the count asked for");
    check(slots_within(at, 0) == 0 && slots_within(at, 1024) == 1 && slots_within(at, 2047) == 2 && slots_within(at, 1 << 20) == 4, "whole slots within a room");
    const VramTier t = landed(open_tier(2, 4, 2, at, ranking).tier);
    check(slots_from_end(t, 1) == 1 && slots_from_end(t, 1024) == 1 + (at[4] - at[3] < 1024) && slots_from_end(t, at.back()) == 4, "the last slots that hold so many bytes");
    const auto to = addresses(t, 4096);
    check(to[4] == 4096 && to[2] == 4096 + 1024 && to[1] == 4096 + 1536 && to[7] == 4096 + 2048 && to[0] == 0, "each expert in its slot");
}

void changes(bool with_ranking) {
    std::mt19937 rng(11);
    for (int round = 0; round < 60; ++round) {
        const int layers = 2 + (int) (rng() % 4), experts = 16, n = experts;
        const int64_t slots = n + rng() % 30;
        Ranked ranking;
        if (with_ranking)
            for (int i = 0; i < 90; ++i) ranking.push_back({(int) (rng() % (unsigned) layers), (int) (rng() % (unsigned) experts)});
        VramTier t = landed(open_tier(layers, experts, layers, even_slots(slots, 256), ranking).tier);
        for (int step = 0; step < 60; ++step) {
            const auto before = all_of(t);
            const unsigned what = rng() % 3;
            if (what == 0 && t.slots >= n) {
                t = lend(std::move(t), n);
                check(all_of(t) == before, "a loan moves nothing");
                for (int32_t s : t.slot_of) check(s < t.slots - n, "windows read no lent slot");
                const TierChange c = take_back(std::move(t));
                t = landed(c.tier);
                check(t.lent.empty() && all_of(t) == before, "the loan comes back where it was");
            } else if (what == 1) {
                const TierChange c = resize(std::move(t), (int64_t) (rng() % (unsigned) (slots + 1)));
                t = landed(c.tier);
                check(all_of(t) == before, "a resize keeps every expert's slot");
            } else if (!with_ranking) {
                std::vector<int32_t> routed;
                for (int i = 0; i < 40; ++i) routed.push_back((int32_t) (rng() % t.slot_of.size()));
                const TierChange c = admit(std::move(t), routed, 5);
                check(c.fill.size() <= 5 && c.tier.filling.size() == c.fill.size(), "a window admits a few");
                t = landed(c.tier);
                const auto after = all_of(t);
                for (const auto& [i, slot] : before) check(after.at(i) == slot, "nothing is evicted");
                for (const auto& [i, slot] : after) {
                    const int64_t share = t.most / layers, l = (int64_t) i / experts;
                    check(slot >= share * l && (l + 1 == layers || slot < share * (l + 1)), "a layer takes its share");
                }
            }
        }
        const auto held = holds(t);
        size_t count = 0;
        for (uint8_t h : held) count += h;
        check(count == all_of(t).size(), "holds counts them all");
    }
}

}  // namespace

int main() {
    ranked();
    sized();
    changes(true);
    changes(false);
    std::printf(failures ? "%d failures\n" : "vram_tier_test: ok\n", failures);
    return failures ? 1 : 0;
}
