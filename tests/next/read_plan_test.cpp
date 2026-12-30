// tests/next/read_plan_test.cpp - a prompt cut into groups of chunks, and the ring its experts pass through, on random cases.
#include "next/calc/read_plan.hpp"
#include "next/calc/ring.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace basalt::next;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok && ++failures <= 30) std::printf("FAIL %s\n", what);
}

void reads() {
    std::mt19937 rng(3);
    for (int round = 0; round < 600; ++round) {
        const int64_t pos = rng() % 5000, n = 1 + rng() % 9000;
        const int rows = 1 << (4 + rng() % 6), chunks = 1 + (int) (rng() % 9);
        const int64_t most = round % 2 == 0 ? INT64_MAX : rows + (int64_t) (rng() % 4000);
        std::set<int64_t> cuts;
        for (int i = 0, k = (int) (rng() % 5); i < k; ++i) cuts.insert(pos + 1 + rng() % n);
        const std::vector<int64_t> stops(cuts.begin(), cuts.end());
        int64_t at = pos;
        size_t met = 0;
        const std::vector<ReadGroup> groups = plan_read(pos, n, stops, rows, chunks, most);
        for (const ReadGroup& g : groups) {
            check(g.pos == at && !g.chunks.empty() && (int) g.chunks.size() <= chunks && g.rows <= most, "a group follows the one before");
            for (const Chunk& c : g.chunks) {
                check(g.pos + c.row == at && c.rows >= 1 && c.rows <= rows, "a chunk follows the one before");
                at += c.rows;
                if (c.stop >= 0) check(c.stop == (int) met && stops[met++] == at, "a chunk ends at its stop");
                else check(!cuts.count(at), "no stop is missed");
            }
            check(g.pos + g.rows == at, "a group's rows");
        }
        check(at == pos + n && met == stops.size(), "the whole prompt, every stop");
        size_t widest = 0;
        for (const ReadGroup& g : groups) widest = std::max(widest, g.chunks.size());
        check(read_ram_rows(groups, rows) == (int64_t) widest * rows, "RAM for the widest group's rows");
    }
}

/// Every piece lies in the ring, and on none that was not said to leave first.
void ring() {
    std::mt19937 rng(7);
    for (int round = 0; round < 60; ++round) {
        Ring r;
        r.bytes = 1000;
        std::vector<Ring::Piece> all;
        int64_t left = 0;
        for (int i = 0; i < 400; ++i) {
            const uint64_t bytes = 1 + rng() % (round % 3 == 0 ? 1000 : 180);
            const RingPlace p = place_next(r, bytes);
            check(p.at + bytes <= r.bytes, "a piece lies whole in the ring");
            check(p.after >= left && p.after <= i, "the oldest leave first");
            for (int64_t k = left = p.after; k < i; ++k)
                check(all[(size_t) k].end <= p.at || all[(size_t) k].at >= p.at + bytes, "a piece lies on none that stays");
            all.push_back({p.at, p.at + bytes});
        }
    }
    Ring r;
    r.bytes = 100;
    std::vector<RingPlace> p;
    for (int i = 0; i < 4; ++i) p.push_back(place_next(r, 30));
    check(p[2].at == 60 && p[2].after == 0 && p[3].at == 0 && p[3].after == 1, "the ring turns where the next piece does not fit");
}

}  // namespace

int main() {
    reads();
    ring();
    if (failures == 0) std::printf("ok\n");
    return failures == 0 ? 0 : 1;
}
