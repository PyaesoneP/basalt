// layer_major_groups_test - a layer-major read's groups (Prefill::layer_major_groups): whole chunks of the cut the
// chunk-by-chunk read makes (a short head chunk, then the chunk size), each group at most the group size but at least
// one chunk, covering the prompt in order with no gap.
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using basalt::prefill::Prefill;
int fails = 0;

void expect(bool ok, const char* what, int64_t n, int64_t chunk, int64_t head, int64_t group) {
    if (ok) return;
    ++fails;
    std::printf("  FAIL %s: n=%lld chunk=%lld head=%lld group=%lld\n", what, (long long) n, (long long) chunk,
                (long long) head, (long long) group);
}

// The chunk-by-chunk cut of a prompt: the boundaries Prefill::Run's chunk_len gives.
std::vector<int64_t> cut(int64_t n, int64_t chunk, int64_t head) {
    std::vector<int64_t> ends;
    const int64_t first = head > 0 && n > chunk ? std::min(head, chunk) : chunk;
    for (int64_t at = 0; at < n;) {
        at = std::min(n, at + (ends.empty() ? first : chunk));
        ends.push_back(at);
    }
    return ends;
}
}  // namespace

int main() {
    int cases = 0;
    for (int64_t n : {1, 100, 6143, 6144, 6145, 30123, 115455, 131072})
        for (int64_t chunk : {6144, 9728})
            for (int64_t head : {0, 1024, 9728})
                for (int64_t group : {1, 6144, 32768, 65536, 1 << 20}) {
                    ++cases;
                    const auto gs = Prefill::layer_major_groups(n, chunk, head, group);
                    const std::vector<int64_t> ends = cut(n, chunk, head);
                    int64_t at = 0;
                    bool ok = !gs.empty();
                    for (const auto& g : gs) {
                        ok = ok && g.a == at && g.b > g.a && g.last > 0 && g.last <= g.b - g.a;
                        // a group ends on a chunk boundary, and its last chunk is that chunk
                        bool on_cut = false;
                        for (size_t i = 0; i < ends.size(); ++i)
                            if (ends[i] == g.b) on_cut = g.b - g.last == (i == 0 ? 0 : ends[i - 1]);
                        ok = ok && on_cut;
                        // at most the group size, unless one chunk alone is larger
                        ok = ok && (g.b - g.a <= group || g.b - g.a == g.last);
                        at = g.b;
                    }
                    expect(ok && at == n, "groups do not cover the prompt in whole chunks", n, chunk, head, group);
                    // no group could take its successor's first chunk and stay within the size
                    for (size_t i = 0; i + 1 < gs.size(); ++i) {
                        int64_t next_end = 0;
                        for (int64_t e : ends)
                            if (e > gs[i].b) { next_end = e; break; }
                        expect(next_end - gs[i].a > group, "a group stops before it is full", n, chunk, head, group);
                    }
                }
    expect(Prefill::layer_major_groups(0, 6144, 0, 32768).empty(), "an empty prompt has a group", 0, 6144, 0, 32768);
    std::printf("layer_major_groups_test: %d cases, %d failed\n", cases, fails);
    return fails ? 1 : 0;
}
