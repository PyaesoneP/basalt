// src/kernels/cpu/mxfp4_mx8.cpp - see mxfp4_mx8.hpp. Built with the AVX2 + FMA flags.
#include "basalt/kernels/cpu/mxfp4_mx8.hpp"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {

namespace {

constexpr int kQK = 32;              // values a block
constexpr size_t kBlock = 17;        // a block's bytes: the UE8M0 scale, then 16 bytes of E2M1 pairs

inline float from_bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// The block's UE8M0 scale from its largest magnitude, the reference's rule (its fused quantizer in
// mistral_large5/nvidia/wide_residual.py): ratio = amax * fl(1 / 448), rounded up to a power of two from its bits (a
// subnormal ratio only above 2^-127), at most 254.
inline uint32_t block_e8m0(float amax) {
    uint32_t bits;
    const float ratio = amax * (1.0f / 448.0f);
    std::memcpy(&bits, &ratio, 4);
    const uint32_t ex = (bits >> 23) & 0xFFu, man = bits & 0x7FFFFFu;
    const uint32_t up = man != 0u && (ex != 0u || man > 0x400000u) ? 1u : 0u;
    return ex + up < 254u ? ex + up : 254u;
}

// Eight values (already divided by the block scale, |v| <= 448) rounded to E4M3, ties to even: the step is 2^(E - 3)
// with E the value's exponent, at least -6 (the subnormals' 2^-9 step).
inline __m256 round_e4m3(__m256 v) {
    const __m256 sign = _mm256_and_ps(v, _mm256_castsi256_ps(_mm256_set1_epi32((int) 0x80000000u)));
    __m256 a = _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_set1_epi32((int) 0x80000000u)), v);
    a = _mm256_min_ps(a, _mm256_set1_ps(448.0f));
    __m256i ex = _mm256_srli_epi32(_mm256_castps_si256(a), 23);              // biased exponent
    ex = _mm256_max_epi32(ex, _mm256_set1_epi32(127 - 6));                   // the subnormal floor
    const __m256i step_b = _mm256_slli_epi32(_mm256_sub_epi32(ex, _mm256_set1_epi32(3)), 23);   // 2^(E - 3)
    const __m256i inv_b = _mm256_slli_epi32(_mm256_sub_epi32(_mm256_set1_epi32(254 + 3), ex), 23);   // 2^(3 - E)
    const __m256 q = _mm256_round_ps(_mm256_mul_ps(a, _mm256_castsi256_ps(inv_b)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_mul_ps(q, _mm256_castsi256_ps(step_b));
    r = _mm256_min_ps(r, _mm256_set1_ps(448.0f));
    return _mm256_or_ps(r, sign);
}

inline float hmax(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Eight E2M1 codes as floats times the block scale. `idx` holds a code in bits 0..3 of each lane and anything above
// bit 3 that a left shift by 28 drops (a zero-extended byte): vpermps reads only bits 0..2, the magnitude, and bit 3
// shifted to bit 31 is the sign.
inline __m256 e2m1x8(__m256i idx, __m256 lut, __m256 scale) {
    const __m256 mag = _mm256_permutevar8x32_ps(lut, idx);
    const __m256i sgn = _mm256_and_si256(_mm256_slli_epi32(idx, 28), _mm256_set1_epi32((int) 0x80000000u));
    return _mm256_mul_ps(_mm256_xor_ps(mag, _mm256_castsi256_ps(sgn)), scale);
}

// R rows against T tokens, R x T accumulators of eight lanes, so the FMAs run R x T independent chains. Every
// accumulator takes its block's four FMAs in the same order (values 0.., 16.., 8.., 24..) whatever R and T are: a
// token's result has the same bits in every tile shape.
template <int R, int T>
inline void tile(const uint8_t* w, size_t row_bytes, int nb, const float* const* act, float* const* out, int r) {
    const __m256 lut = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    __m256 acc[R][T];
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < T; ++t) acc[i][t] = _mm256_setzero_ps();
    const uint8_t* rows[R];
    for (int i = 0; i < R; ++i) rows[i] = w + (size_t) (r + i) * row_bytes;
    for (int b = 0; b < nb; ++b) {
        const int c = b * kQK;
        // half p: bytes 8p..8p+7, whose low nibbles are values 8p.. and high nibbles values 16 + 8p..
        for (int p = 0; p < 2; ++p) {
            __m256 alo[T], ahi[T];
            for (int t = 0; t < T; ++t) {
                alo[t] = _mm256_loadu_ps(act[t] + c + 8 * p);
                ahi[t] = _mm256_loadu_ps(act[t] + c + 16 + 8 * p);
            }
            for (int i = 0; i < R; ++i) {
                const uint8_t* blk = rows[i] + (size_t) b * kBlock;
                const __m256 sc = _mm256_castsi256_ps(_mm256_set1_epi32(blk[0] ? (int) blk[0] << 23 : 0x00400000));
                const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk + 1 + 8 * p)));
                const __m256 wlo = e2m1x8(lo, lut, sc), whi = e2m1x8(_mm256_srli_epi32(lo, 4), lut, sc);
                for (int t = 0; t < T; ++t) {
                    acc[i][t] = _mm256_fmadd_ps(wlo, alo[t], acc[i][t]);
                    acc[i][t] = _mm256_fmadd_ps(whi, ahi[t], acc[i][t]);
                }
            }
        }
    }
    for (int i = 0; i < R; ++i)
        for (int t = 0; t < T; ++t) out[t][r + i] = hsum(acc[i][t]);
}

template <int R, int T>
inline void rows_of(const uint8_t* w, size_t row_bytes, int nb, const float* const* act, float* const* out, int r0,
                    int r1) {
    int r = r0;
    for (; r + R <= r1; r += R) tile<R, T>(w, row_bytes, nb, act, out, r);
    for (; r < r1; ++r) tile<1, T>(w, row_bytes, nb, act, out, r);
}

}  // namespace

void mxfp8_round_rows(const float* x, float* y, int64_t n) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int64_t b = 0; b < n; b += kQK) {
        __m256 v[4];
        __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm256_loadu_ps(x + b + 8 * i);
            m = _mm256_max_ps(m, _mm256_and_ps(v[i], absmask));
        }
        const uint32_t e8 = block_e8m0(hmax(m));
        // the reference's 1 / scale: 0 at e8m0 0 (the block goes to zeros, signs kept), the bits (254 - e8m0) << 23
        // otherwise; the scale itself is a normal float for e8m0 >= 1
        const __m256 inv = _mm256_set1_ps(e8 == 0u ? 0.0f : from_bits((254u - e8) << 23));
        const __m256 scale = _mm256_set1_ps(from_bits((e8 == 0u ? 1u : e8) << 23));
        for (int i = 0; i < 4; ++i)
            _mm256_storeu_ps(y + b + 8 * i, _mm256_mul_ps(round_e4m3(_mm256_mul_ps(v[i], inv)), scale));
    }
}

void mxfp4_f32_rows(const uint8_t* w, size_t row_bytes, int k, const float* const* act, int nt, float* const* out, int r0,
                    int r1) {
    const int nb = k / kQK;
    for (int t0 = 0; t0 < nt;) {
        const int left = nt - t0;
        if (left >= 8) { rows_of<1, 8>(w, row_bytes, nb, act + t0, out + t0, r0, r1); t0 += 8; }
        else if (left >= 4) { rows_of<2, 4>(w, row_bytes, nb, act + t0, out + t0, r0, r1); t0 += 4; }
        else if (left >= 2) { rows_of<4, 2>(w, row_bytes, nb, act + t0, out + t0, r0, r1); t0 += 2; }
        else { rows_of<8, 1>(w, row_bytes, nb, act + t0, out + t0, r0, r1); t0 += 1; }
    }
}

}  // namespace basalt::kernels::cpu
