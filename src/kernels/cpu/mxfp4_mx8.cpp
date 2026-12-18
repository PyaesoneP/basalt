// src/kernels/cpu/mxfp4_mx8.cpp - see mxfp4_mx8.hpp. Built with the AVX2 + FMA flags.
#include "basalt/kernels/cpu/mxfp4_mx8.hpp"

#include <immintrin.h>

#include <cstring>

namespace basalt::kernels::cpu {

namespace {

constexpr int kQK = 32;              // values a block
constexpr size_t kBlock = 17;        // a block's bytes: the UE8M0 scale, then 16 bytes of E2M1 pairs

inline float exp2i(int e) {          // 2^e for e in [-127, 127], as the float's bits
    uint32_t b = e >= -126 ? (uint32_t) (e + 127) << 23 : 0x00400000u;   // 2^-127 is the subnormal 0x00400000
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

// The block's scale exponent from its largest magnitude: ceil(log2(amax / 448)), clamped.
inline int block_exp(float amax) {
    if (!(amax > 0.0f)) return -127;
    const float ratio = amax / 448.0f;
    uint32_t bits;
    std::memcpy(&bits, &ratio, 4);
    int e;
    if ((bits >> 23) == 0) {   // subnormal ratio: below 2^-126
        e = -126;
    } else {
        e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    }
    return e < -127 ? -127 : e > 127 ? 127 : e;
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

// Eight E2M1 codes (the low 4 bits of each lane) as floats times the block scale.
inline __m256 e2m1x8(__m256i idx, __m256 lut, __m256 scale) {
    const __m256 mag = _mm256_permutevar8x32_ps(lut, idx);   // the low 3 bits pick the magnitude
    const __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(idx, _mm256_set1_epi32(8)), 28);
    return _mm256_mul_ps(_mm256_xor_ps(mag, _mm256_castsi256_ps(sgn)), scale);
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
        const int e = block_exp(hmax(m));
        const __m256 inv = _mm256_set1_ps(exp2i(-e < 127 ? -e : 127)), scale = _mm256_set1_ps(exp2i(e));
        // e = -127 (an all-zero or tiny block): 2^127 overflows nothing, the block's values are below 2^-118
        for (int i = 0; i < 4; ++i)
            _mm256_storeu_ps(y + b + 8 * i, _mm256_mul_ps(round_e4m3(_mm256_mul_ps(v[i], inv)), scale));
    }
}

void mxfp4_f32_rows(const uint8_t* w, size_t row_bytes, int k, const float* const* act, int nt, float* const* out, int r0,
                    int r1) {
    const __m256 lut = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m256i nib = _mm256_set1_epi32(0x0F);
    const int nb = k / kQK;
    constexpr int kTok = 16;   // tokens a pass keeps accumulators for
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        for (int t0 = 0; t0 < nt; t0 += kTok) {
            const int tn = nt - t0 < kTok ? nt - t0 : kTok;
            __m256 acc[kTok];
            for (int t = 0; t < tn; ++t) acc[t] = _mm256_setzero_ps();
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t) b * kBlock;
                const __m256 scale = _mm256_set1_ps(exp2i((int) blk[0] - 127));
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
                // values 0..15 are the low nibbles of bytes 0..15, values 16..31 the high nibbles
                const __m256i lo0 = _mm256_cvtepu8_epi32(q), lo1 = _mm256_cvtepu8_epi32(_mm_srli_si128(q, 8));
                const __m256 w0 = e2m1x8(_mm256_and_si256(lo0, nib), lut, scale);
                const __m256 w1 = e2m1x8(_mm256_and_si256(lo1, nib), lut, scale);
                const __m256 w2 = e2m1x8(_mm256_srli_epi32(lo0, 4), lut, scale);
                const __m256 w3 = e2m1x8(_mm256_srli_epi32(lo1, 4), lut, scale);
                const int c = b * kQK;
                for (int t = 0; t < tn; ++t) {
                    const float* a = act[t0 + t] + c;
                    __m256 s = acc[t];
                    s = _mm256_fmadd_ps(w0, _mm256_loadu_ps(a), s);
                    s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(a + 8), s);
                    s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(a + 16), s);
                    s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(a + 24), s);
                    acc[t] = s;
                }
            }
            for (int t = 0; t < tn; ++t) out[t0 + t][r] = hsum(acc[t]);
        }
    }
}

}  // namespace basalt::kernels::cpu
