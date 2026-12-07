// src/kernels/cpu/fp8block.cpp - the FP8 block-scaled matvec on the CPU: AVX2 with FMA when the build has them, scalar
// otherwise.
#include "basalt/kernels/fp8block.hpp"

#include <cmath>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define BASALT_FP8B_AVX2 1
#else
#define BASALT_FP8B_AVX2 0
#endif

namespace basalt::kernels::fp8b {
namespace {

constexpr int kMaxTokens = 8;

inline float bits_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

#if !BASALT_FP8B_AVX2
void rows_scalar(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, const float* x, int nt, float* y,
                 int64_t r0, int64_t r1) {
    const int64_t nbc = cols / kBlock;
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* wr = codes + r * cols;
        const float* sr = scales + (r / kBlock) * nbc;
        for (int t = 0; t < nt; ++t) {
            const float* xt = x + (int64_t) t * cols;
            float acc = 0.f;
            for (int64_t cb = 0; cb < nbc; ++cb) {
                float blk = 0.f;
                for (int64_t k = 0; k < kBlock; ++k) blk += e4m3_value(wr[cb * kBlock + k]) * xt[cb * kBlock + k];
                acc += sr[cb] * blk;
            }
            y[(int64_t) t * rows + r] = acc;
        }
    }
}
#else
// Eight E4M3 codes as floats. A normal code (exponent e, mantissa m) is (1 + m / 8) * 2^(e - 7), whose float bits are
// (e + 120) << 23 | m << 20. A subnormal (e = 0) is m * 2^-9.
inline __m256 e4m3x8(const uint8_t* p) {
    const __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    const __m256i e = _mm256_and_si256(_mm256_srli_epi32(c, 3), _mm256_set1_epi32(0xF));
    const __m256i m = _mm256_and_si256(c, _mm256_set1_epi32(0x7));
    const __m256i normal = _mm256_or_si256(_mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(120)), 23),
                                           _mm256_slli_epi32(m, 20));
    const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(m), _mm256_set1_ps(0.001953125f));
    const __m256 is_sub = _mm256_castsi256_ps(_mm256_cmpeq_epi32(e, _mm256_setzero_si256()));
    const __m256 v = _mm256_blendv_ps(_mm256_castsi256_ps(normal), sub, is_sub);
    const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(c, _mm256_set1_epi32(0x80)), 24));
    return _mm256_or_ps(v, sign);
}

inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Each weight is decoded once and multiplied into the accumulators of all NT tokens.
template <int NT>
void rows_avx2(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, const float* x, float* y,
               int64_t r0, int64_t r1) {
    const int64_t nbc = cols / kBlock;
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* wr = codes + r * cols;
        const float* sr = scales + (r / kBlock) * nbc;
        __m256 row[NT];
        for (int t = 0; t < NT; ++t) row[t] = _mm256_setzero_ps();
        for (int64_t cb = 0; cb < nbc; ++cb) {
            __m256 blk[NT];
            for (int t = 0; t < NT; ++t) blk[t] = _mm256_setzero_ps();
            for (int64_t k = 0; k < kBlock; k += 8) {
                const __m256 w = e4m3x8(wr + cb * kBlock + k);
                for (int t = 0; t < NT; ++t)
                    blk[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + (int64_t) t * cols + cb * kBlock + k), blk[t]);
            }
            const __m256 s = _mm256_set1_ps(sr[cb]);
            for (int t = 0; t < NT; ++t) row[t] = _mm256_fmadd_ps(s, blk[t], row[t]);
        }
        for (int t = 0; t < NT; ++t) y[(int64_t) t * rows + r] = hsum(row[t]);
    }
}
#endif

}  // namespace

float e4m3_value(uint8_t code) {
    if ((code & 0x7Fu) == 0x7Fu) return NAN;
    const uint32_t e = (code >> 3) & 0xFu, m = code & 0x7u;
    const float v = e == 0 ? (float) m * 0.001953125f : bits_float(((e + 120u) << 23) | (m << 20));
    return (code & 0x80u) ? -v : v;
}

void matvec_cpu(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, const float* x, int nt, float* y,
                int64_t r0, int64_t r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxTokens) {
        const int n = nt - t0 < kMaxTokens ? nt - t0 : kMaxTokens;
        const float* xs = x + (int64_t) t0 * cols;
        float* ys = y + (int64_t) t0 * rows;
#if BASALT_FP8B_AVX2
        switch (n) {
            case 1: rows_avx2<1>(codes, scales, rows, cols, xs, ys, r0, r1); break;
            case 2: rows_avx2<2>(codes, scales, rows, cols, xs, ys, r0, r1); break;
            case 3: rows_avx2<3>(codes, scales, rows, cols, xs, ys, r0, r1); break;
            case 4: rows_avx2<4>(codes, scales, rows, cols, xs, ys, r0, r1); break;
            case 5: rows_avx2<5>(codes, scales, rows, cols, xs, ys, r0, r1); break;
            case 6: rows_avx2<6>(codes, scales, rows, cols, xs, ys, r0, r1); break;
            case 7: rows_avx2<7>(codes, scales, rows, cols, xs, ys, r0, r1); break;
            default: rows_avx2<8>(codes, scales, rows, cols, xs, ys, r0, r1); break;
        }
#else
        rows_scalar(codes, scales, rows, cols, xs, n, ys, r0, r1);
#endif
    }
}

// The blob layout's byte counts (moe_blob_bytes / moe_workspace_bytes): host-side layout arithmetic
// inline in fp8block.hpp, so CPU-only targets size blobs without linking CUDA and kernels-only
// targets link without kernels_cpu.

}  // namespace basalt::kernels::fp8b
