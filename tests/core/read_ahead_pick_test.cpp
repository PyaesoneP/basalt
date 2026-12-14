// The read-ahead's pick rule (core/read_ahead.hpp) on given router logits: each token's lead over its own k-th, the best
// token per expert, a margin below zero, the skip and the cap.
#include "basalt/core/read_ahead.hpp"

#include <cstdio>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%-64s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) ++fails;
}

// the pick on given logits (the approximate pass's): each token's lead over its own k-th, the best token per expert,
// a margin below zero taking experts just under the k-th, the skip and the cap
void logits_pick_case() {
    const int NE = 8, K = 2;
    //                     e:  0     1     2     3     4     5     6     7
    const float z[2 * NE] = {5.0f, 4.0f, 3.9f, 1.0f, 0.0f, 0.0f, 0.0f, 3.0f,    // token 0: k-th 4.0
                             0.0f, 0.0f, 0.0f, 2.0f, 6.0f, 1.5f, 0.0f, 0.0f};   // token 1: k-th 2.0
    auto none = [](int) { return false; };
    int32_t out[8];
    // leads: e0 +1.0, e4 +4.0, e1 0, e3 0, e2 -0.1, e5 -0.5, e7 -1.0
    int n = basalt::core::read_ahead_pick(z, 2, NE, K, 0.1f, none, out, 8);
    check(n == 2 && out[0] == 4 && out[1] == 0, "logits pick: over the margin, the largest lead first");
    n = basalt::core::read_ahead_pick(z, 2, NE, K, -0.5f, none, out, 8);
    bool ok = n == 6 && out[0] == 4 && out[1] == 0 && out[4] == 2 && out[5] == 5;
    check(ok, "logits pick: a margin below zero takes the experts just under the k-th");
    n = basalt::core::read_ahead_pick(z, 2, NE, K, -0.5f, [](int e) { return e == 0; }, out, 3);
    check(n == 3 && out[0] == 4 && out[1] != 0 && out[2] != 0, "logits pick: skipped experts are left out, capped");
    check(basalt::core::read_ahead_pick(z, 2, NE, 0, 0.1f, none, out, 8) == 0, "logits pick: no pick without a k");
}

}  // namespace

int main() {
    logits_pick_case();
    std::printf("%s\n", fails == 0 ? "read_ahead_pick_test: all passed" : "read_ahead_pick_test: FAILED");
    return fails == 0 ? 0 : 1;
}
