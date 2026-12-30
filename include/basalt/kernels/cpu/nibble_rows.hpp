// include/basalt/kernels/cpu/nibble_rows.hpp - a matrix of 4-bit codes by rows of 8-bit blocks, on AVX2.
#pragma once

#include <cstdint>

namespace basalt::kernels::cpu {

/// A matrix whose rows have `blocks` blocks of 32 values. A block is 16 bytes and a scale: value i is the low half of byte i,
/// value i + 16 its high half, each code 8 above its value.
struct NibbleMatrix {
    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    int blocks = 0;
};
constexpr int kNibbleMostInputs = 8;

/// out[input * stride + row] of the matrix's rows [from, to) by `inputs` rows of q8_1 blocks, one behind the other.
void nibble_rows(const NibbleMatrix& m, const uint8_t* x, int inputs, int from, int to, float* out, int stride);

}  // namespace basalt::kernels::cpu
