// src/kernels/cpu/nibble_rows.cpp - see nibble_rows.hpp.
#include "basalt/kernels/cpu/nibble_rows.hpp"

#include <cstddef>
#include <cstring>
#include <immintrin.h>

namespace basalt::kernels::cpu {
namespace {

constexpr int kInputBlock = 36;   // q8_1: a 16-bit scale, a 16-bit sum, 32 bytes

inline float sum_of(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

inline float scale_of(const uint8_t* block) {
    uint16_t bits;
    std::memcpy(&bits, block, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

}  // namespace

void nibble_rows(const NibbleMatrix& m, const uint8_t* x, int inputs, int from, int to, float* out, int stride) {
    const __m128i low = _mm_set1_epi8(0x0f), middle = _mm_set1_epi8(8);
    for (int r = from; r < to; ++r) {
        const uint8_t* const codes = m.codes + (size_t) r * (size_t) m.blocks * 16;
        const float* const scales = m.scales + (size_t) r * (size_t) m.blocks;
        __m256 sum[kNibbleMostInputs];
        for (int i = 0; i < inputs; ++i) sum[i] = _mm256_setzero_ps();
        for (int b = 0; b < m.blocks; ++b) {
            const __m128i both = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + b * 16));
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_and_si128(both, low), middle));
            const __m256i w1 = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(both, 4), low), middle));
            for (int i = 0; i < inputs; ++i) {
                const uint8_t* const block = x + ((size_t) i * (size_t) m.blocks + (size_t) b) * kInputBlock;
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4));
                const __m256i products = _mm256_add_epi32(_mm256_madd_epi16(w0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v))),
                                                          _mm256_madd_epi16(w1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1))));
                sum[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(products), _mm256_set1_ps(scales[b] * scale_of(block)), sum[i]);
            }
        }
        for (int i = 0; i < inputs; ++i) out[i * stride + r] = sum_of(sum[i]);
    }
}

}  // namespace basalt::kernels::cpu
