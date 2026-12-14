// The expert read plan (core/expert_read_plan.hpp) on given pieces and slots: the unbuffered-span test, the chunk
// splits of the batch read and the read-ahead, the read-ahead's cancel rule and the staging pool's victim.
#include "basalt/core/expert_read_plan.hpp"

#include <cstdio>

namespace {

using basalt::core::FilePiece;

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%-64s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) ++fails;
}

FilePiece piece(int fd, uint64_t off, uint64_t bytes, int direct) {
    FilePiece p;
    p.fd = fd;
    p.offset = off;
    p.bytes = bytes;
    p.direct = direct;
    return p;
}

void direct_span_case() {
    FilePiece p[3] = {piece(3, 0, 10, 7), piece(3, 10, 10, 7), piece(3, 20, 10, 7)};
    check(basalt::core::direct_span(p), "direct span: one file, all unbuffered");
    p[1].direct = -1;
    check(!basalt::core::direct_span(p), "direct span: a demoted descriptor reads buffered");
    p[1].direct = 7;
    p[2].fd = 4;
    check(!basalt::core::direct_span(p), "direct span: pieces in two files");
}

void chunks_case() {
    // roles at 5000 .. 5000 + 3 x 100000: the span is rounded out to [4096, 307200)
    const FilePiece p[3] = {piece(3, 5000, 100000, 7), piece(3, 105000, 100000, 7), piece(3, 205000, 100000, 7)};
    const basalt::core::ChunkPlan c = basalt::core::chunks_of(p, 3);
    check(c.alo == 4096 && c.ahi == 307200, "chunks: the span is page-aligned outward");
    check(c.per % 4096 == 0 && c.per == 102400 && c.count() == 3, "chunks: three page-rounded parts");
    bool covered = true;
    uint64_t at = c.alo;
    for (uint64_t a = c.alo; a < c.ahi; a += c.per) {
        covered = covered && a == at;
        at = a + c.per < c.ahi ? a + c.per : c.ahi;
    }
    check(covered && at == c.ahi, "chunks: the parts cover the span with no gap");
    const basalt::core::ChunkPlan n = basalt::core::chunks_near(p, 512u << 10);
    check(n.count() == 1 && n.per >= n.ahi - n.alo, "chunks near 512 KiB: a 296 KiB span is one chunk");
    const FilePiece big[3] = {piece(3, 0, 1u << 20, 7), piece(3, 1u << 20, 1u << 20, 7), piece(3, 2u << 20, 1u << 20, 7)};
    const basalt::core::ChunkPlan b = basalt::core::chunks_near(big, 512u << 10);
    check(b.count() == 6 && b.per == (512u << 10), "chunks near 512 KiB: a 3 MiB span is six");
}

void ahead_stale_case() {
    const int64_t NE = 512;
    const int32_t routed[2] = {7, 9};
    check(basalt::core::ahead_stale(-1, NE, 5, routed, 2), "stale: an empty slot");
    check(basalt::core::ahead_stale(4 * NE + 7, NE, 5, routed, 2), "stale: an earlier layer");
    check(!basalt::core::ahead_stale(5 * NE + 9, NE, 5, routed, 2), "stale: this layer, routed");
    check(basalt::core::ahead_stale(5 * NE + 8, NE, 5, routed, 2), "stale: this layer, not routed");
    check(!basalt::core::ahead_stale(6 * NE + 1, NE, 5, routed, 2), "stale: a later layer is still a prediction");
}

void stage_victim_case() {
    std::vector<basalt::core::StageSlot> s(3);
    s[0].gen = 4, s[1].gen = 2, s[2].gen = 3;
    check(basalt::core::stage_victim(s, 6) == 1, "victim: the oldest of those old enough");
    check(basalt::core::stage_victim(s, 5) == 1, "victim: only the old enough count");
    check(basalt::core::stage_victim(s, 4) == 3, "victim: none old enough adds a slot");
    check(basalt::core::stage_victim({}, 9) == 0, "victim: an empty pool adds a slot");
}

}  // namespace

int main() {
    direct_span_case();
    chunks_case();
    ahead_stale_case();
    stage_victim_case();
    if (fails) std::printf("%d FAILED\n", fails);
    return fails ? 1 : 0;
}
