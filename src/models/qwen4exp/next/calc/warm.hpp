// src/models/qwen4exp/next/calc/warm.hpp - the CPU's guess at the next layer's likeliest expert, from this layer's input and
// the next one's router in 4 bits. It chooses only what is brought into the CPU's caches early.
#pragma once

#include "basalt/kernels/cpu/nibble_rows.hpp"
#include "models/qwen4exp/next/data/weights.hpp"

#include <vector>

namespace basalt::qwen4exp {

/// Every layer's router [experts][width] as a kernels::cpu::NibbleMatrix.
struct RouterGuess {
    int experts = 0, width = 0;
    std::vector<uint8_t> codes;
    std::vector<float> scales;
};
RouterGuess empty_guess(int layers, int experts, int width);
/// Puts layer `l`'s router of 16-bit values in; `f16`: they are F16, else BF16.
void put_router(RouterGuess& g, int l, const uint16_t* values, bool f16);
bk::cpu::NibbleMatrix router_of(const RouterGuess& g, int l);

/// The expert off the card (slot -1) with the most weight among each row's `used` likeliest, or -1.
int likeliest_off_card(const float* scores, int rows, int experts, int used, const int32_t* slot);

}  // namespace basalt::qwen4exp
