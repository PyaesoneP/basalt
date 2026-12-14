// src/core/read_ahead.cpp - the read-ahead's pick rule.
#include "basalt/core/read_ahead.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

namespace basalt::core {

int read_ahead_pick(const float* z, int64_t n_tok, int n_expert, int k, float margin,
                    const std::function<bool(int)>& skip, int32_t* out, int most) {
    if (n_expert > 512 || k < 1 || k > n_expert || most < 1) return 0;
    const int NE = n_expert;
    float best[512], sorted[512];
    std::fill(best, best + NE, -INFINITY);
    for (int64_t i = 0; i < n_tok; ++i) {
        const float* zi = z + (size_t) i * NE;
        std::copy(zi, zi + NE, sorted);
        std::nth_element(sorted, sorted + (k - 1), sorted + NE, std::greater<float>());
        const float kth = sorted[k - 1];
        for (int e = 0; e < NE; ++e) best[e] = std::max(best[e], zi[e] - kth);
    }
    int np = 0;
    for (int e = 0; e < NE; ++e) {
        if (!(best[e] >= margin) || skip(e)) continue;
        if (np == most && best[e] <= best[out[most - 1]]) continue;
        int j = np < most ? np++ : most - 1;
        while (j > 0 && best[out[j - 1]] < best[e]) { out[j] = out[j - 1]; --j; }
        out[j] = e;
    }
    return np;
}

}  // namespace basalt::core
