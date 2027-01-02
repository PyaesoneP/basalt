// src/next/calc/prefix_anchor.hpp - how a held conversation meets a prompt.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>

namespace basalt::next {

/// How a held sequence meets a prompt.
struct HeldMeet {
    int64_t held = 0;
    int64_t resume = 0;
    bool exact = false;
    bool respelled() const { return held > 0 && !exact; }
};

/// Find a held prefix, including one whose tokenization differs from the prompt's.
template <class Bytes>
HeldMeet meet_held(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, bool respell, Bytes bytes) {
    if (h < 1 || n < 1) return {};
    const int64_t k = std::mismatch(held, held + std::min(h, n), prompt).first - held;
    if (k == h) return h < n ? HeldMeet{h, h, true} : HeldMeet{};
    if (!respell || k == 0) return {};
    int64_t i = k, j = k;
    size_t hoff = 0, poff = 0;
    while (i < h) {
        if (j >= n) return {};
        const std::string_view hb = bytes(held[i]), pb = bytes(prompt[j]);
        if (hb.empty() || pb.empty()) {
            if (hoff != 0 || poff != 0 || held[i] != prompt[j]) return {};
            ++i, ++j;
            continue;
        }
        const size_t take = std::min(hb.size() - hoff, pb.size() - poff);
        if (hb.compare(hoff, take, pb.data() + poff, take) != 0) return {};
        hoff += take, poff += take;
        if (hoff == hb.size()) hoff = 0, ++i;
        if (poff == pb.size()) poff = 0, ++j;
    }
    if (poff != 0 || j >= n) return {};
    return {h, j, false};
}

/// Whether a prompt that grows still leaves room for the reply.
inline bool respell_fits(int64_t grown, int64_t n, int64_t want, int64_t ctx) {
    return grown <= n || (ctx >= 8 && grown <= ctx - 8 && want <= ctx - 8 - grown);
}

/// Replace the held ids with the prompt ids they spell.
template <class Out>
void splice_held(const int32_t* held, const HeldMeet& m, const int32_t* prompt, int64_t n, std::vector<Out>& out) {
    std::vector<Out> next;
    next.reserve((size_t) (m.held + n - m.resume));
    next.insert(next.end(), held, held + m.held);
    next.insert(next.end(), prompt + m.resume, prompt + n);
    out.swap(next);
}

}  // namespace basalt::next
