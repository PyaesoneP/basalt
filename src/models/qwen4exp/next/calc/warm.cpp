// src/models/qwen4exp/next/calc/warm.cpp - see warm.hpp.
#include "models/qwen4exp/next/calc/warm.hpp"

#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

namespace basalt::qwen4exp {
namespace {

constexpr int kBlock = 32;

float value_of(uint16_t bits, bool f16) { return f16 ? bk::f32_from_f16(bits) : std::bit_cast<float>((uint32_t) bits << 16); }

}  // namespace

RouterGuess empty_guess(int layers, int experts, int width) {
    RouterGuess g;
    g.experts = experts, g.width = width;
    const size_t values = (size_t) layers * (size_t) experts * (size_t) width;
    g.codes.resize(values / 2), g.scales.resize(values / kBlock);
    return g;
}

void put_router(RouterGuess& g, int l, const uint16_t* values, bool f16) {
    const size_t blocks = (size_t) g.experts * (size_t) g.width / kBlock, first = (size_t) l * blocks;
    for (size_t b = 0; b < blocks; ++b) {
        float v[kBlock], most = 0;
        for (int i = 0; i < kBlock; ++i) v[i] = value_of(values[b * kBlock + (size_t) i], f16), most = std::max(most, std::fabs(v[i]));
        const float step = most / 7.0f;
        const auto code = [&](int i) { return step > 0 ? std::clamp((int) std::lrintf(v[i] / step), -7, 7) + 8 : 8; };
        g.scales[first + b] = step;
        for (int i = 0; i < kBlock / 2; ++i) g.codes[(first + b) * kBlock / 2 + (size_t) i] = (uint8_t) (code(i) | code(i + 16) << 4);
    }
}

bk::cpu::NibbleMatrix router_of(const RouterGuess& g, int l) {
    const int blocks = g.width / kBlock;
    const size_t first = (size_t) l * (size_t) g.experts * (size_t) blocks;
    return {g.codes.data() + first * kBlock / 2, g.scales.data() + first, blocks};
}

int likeliest_off_card(const float* scores, int rows, int experts, int used, const int32_t* slot) {
    std::vector<float> weight((size_t) experts);
    std::vector<int> order((size_t) experts);
    for (int r = 0; r < rows; ++r) {
        const float* const z = scores + r * experts;
        for (int e = 0; e < experts; ++e) order[(size_t) e] = e;
        std::partial_sort(order.begin(), order.begin() + used, order.end(), [&](int a, int b) { return z[a] > z[b] || (z[a] == z[b] && a < b); });
        float all = 0;
        for (int i = 0; i < used; ++i) all += std::exp(z[order[(size_t) i]] - z[order[0]]);
        for (int i = 0; i < used; ++i) weight[(size_t) order[(size_t) i]] += std::exp(z[order[(size_t) i]] - z[order[0]]) / all;
    }
    int best = -1;
    for (int e = 0; e < experts; ++e)
        if (slot[e] < 0 && weight[(size_t) e] > (best < 0 ? 0.0f : weight[(size_t) best])) best = e;
    return best;
}

}  // namespace basalt::qwen4exp
