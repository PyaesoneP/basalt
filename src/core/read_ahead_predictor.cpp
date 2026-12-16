// src/core/read_ahead_predictor.cpp - the read-ahead's learned predictor: scoring, its file, and the ridge solve.
#include "basalt/core/read_ahead_predictor.hpp"

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <immintrin.h>

namespace basalt::core {

namespace {
constexpr uint32_t kMagic = 0x50415242u;   // "BRAP"
constexpr uint32_t kVersion = 1;

// one int8 row (a scale per 32 values) on an activation quantized the same way, held as int16
BASALT_TARGET_AVX2_FMA_F16C float row_dot(const int8_t* w, const float* ws, const int16_t* x, const float* xs, int nb) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i q = _mm256_loadu_si256((const __m256i*) (w + b * 32));
        const __m256i w0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)), w1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q, 1));
        const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(w0, _mm256_loadu_si256((const __m256i*) (x + b * 32))),
                                           _mm256_madd_epi16(w1, _mm256_loadu_si256((const __m256i*) (x + b * 32 + 16))));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(ws[b] * xs[b]), acc);
    }
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
    return _mm_cvtss_f32(v);
}

// sum a[i] * b[i]: four partial sums, so the loop does not wait on one add chain
double dot(const double* a, const double* b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

// 32 values to int8 codes and their scale (amax / 127)
void quantize_block(const float* x, int8_t* q, float& s) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    s = amax / 127.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    for (int i = 0; i < 32; ++i) q[i] = (int8_t) std::lrintf(x[i] * inv);
}
}  // namespace

void ReadAheadPredictor::resize(int layers, int embd, int experts, int top_k, int lead_layers) {
    n_layers = layers;
    n_embd = embd;
    n_expert = experts;
    k = top_k;
    lead = lead_layers;
    q.assign((size_t) layers * experts * embd, 0);
    s.assign((size_t) layers * experts * (embd / 32), 0.0f);
    b.assign((size_t) layers * experts, 0.0f);
}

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

int ReadAheadPredictor::pick(int t, const float* x_f, int64_t n_tok, const std::function<bool(int)>& skip,
                             int32_t* out, int most) const {
    if (t < lead || t >= n_layers || n_expert > 512 || k < 1 || k > n_expert || most < 1) return 0;
    const int N = n_embd, NE = n_expert, NB = N / 32;
    thread_local std::vector<int16_t> xq;
    thread_local std::vector<int8_t> x8;
    thread_local std::vector<float> xs, z;
    xq.resize((size_t) N);
    x8.resize((size_t) N);
    xs.resize((size_t) NB);
    z.resize((size_t) n_tok * NE);
    const int8_t* Q = q.data() + (size_t) t * NE * N;
    const float* S = s.data() + (size_t) t * NE * NB;
    const float* B = b.data() + (size_t) t * NE;
    for (int64_t i = 0; i < n_tok; ++i) {
        const float* x = x_f + (size_t) i * N;
        for (int bl = 0; bl < NB; ++bl) quantize_block(x + bl * 32, x8.data() + bl * 32, xs[(size_t) bl]);
        for (int j = 0; j < N; ++j) xq[(size_t) j] = x8[(size_t) j];
        for (int e = 0; e < NE; ++e)
            z[(size_t) i * NE + e] = row_dot(Q + (size_t) e * N, S + (size_t) e * NB, xq.data(), xs.data(), NB) + B[e];
    }
    return read_ahead_pick(z.data(), n_tok, NE, k, kReadAheadMargin, skip, out, most);
}

void ReadAheadPredictor::set_layer(int t, const double* W) {
    const int N = n_embd, NE = n_expert, NB = N / 32;
    std::vector<float> row((size_t) N);
    for (int e = 0; e < NE; ++e) {
        for (int i = 0; i < N; ++i) row[(size_t) i] = (float) W[(size_t) i * NE + e];
        for (int bl = 0; bl < NB; ++bl)
            quantize_block(row.data() + bl * 32, q.data() + ((size_t) t * NE + e) * N + bl * 32,
                           s[((size_t) t * NE + e) * NB + bl]);
        b[(size_t) t * NE + e] = (float) W[(size_t) N * NE + e];
    }
}

uint64_t router_fingerprint(const int8_t* q, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t) q[i]) * 1099511628211ull;
    return h;
}

bool save_read_ahead_predictor(const std::string& path, const ReadAheadPredictor& p, std::string& err) {
    const uint32_t hdr[8] = {kMagic, kVersion, (uint32_t) p.n_layers, (uint32_t) p.n_embd, (uint32_t) p.n_expert,
                             (uint32_t) p.k, (uint32_t) p.lead, 0};
    const uint64_t meta[2] = {p.tokens, p.fingerprint};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "cannot create " + tmp;
        return false;
    }
    // the format is little-endian: so is every machine this engine runs on
    bool ok = std::fwrite(hdr, 4, 8, f) == 8 && std::fwrite(meta, 8, 2, f) == 2 &&
              std::fwrite(p.q.data(), 1, p.q.size(), f) == p.q.size() &&
              std::fwrite(p.s.data(), 4, p.s.size(), f) == p.s.size() &&
              std::fwrite(p.b.data(), 4, p.b.size(), f) == p.b.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "cannot write " + path;
        return false;
    }
    return true;
}

bool load_read_ahead_predictor(const std::string& path, ReadAheadPredictor& p, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    uint32_t hdr[8] = {};
    uint64_t meta[2] = {};
    bool ok = std::fread(hdr, 4, 8, f) == 8 && std::fread(meta, 8, 2, f) == 2 && hdr[0] == kMagic &&
              hdr[1] == kVersion && hdr[2] > 0 && hdr[2] <= 4096 && hdr[3] > 0 && hdr[3] % 32 == 0 &&
              hdr[3] <= 65536 && hdr[4] > 0 && hdr[4] <= 512 && hdr[5] > 0 && hdr[5] <= hdr[4] && hdr[6] > 0 &&
              hdr[6] < hdr[2];   // lead 0 would read nothing ahead
    if (ok) {
        p.resize((int) hdr[2], (int) hdr[3], (int) hdr[4], (int) hdr[5], (int) hdr[6]);
        p.tokens = meta[0];
        p.fingerprint = meta[1];
        ok = std::fread(p.q.data(), 1, p.q.size(), f) == p.q.size() &&
             std::fread(p.s.data(), 4, p.s.size(), f) == p.s.size() &&
             std::fread(p.b.data(), 4, p.b.size(), f) == p.b.size() && std::fgetc(f) == EOF;
    }
    std::fclose(f);
    if (!ok) err = path + " is not a read-ahead predictor of this format";
    return ok;
}

bool ridge_solve(std::vector<double>& A, const double* C, int m, int nz, double lam, double* W) {
    double tr = 0.0;
    for (int i = 0; i < m; ++i) tr += A[(size_t) i * m + i];
    const double add = lam * tr / m;
    for (int i = 0; i < m; ++i) A[(size_t) i * m + i] += add;
    // Cholesky, A = L L^T, L in the lower triangle (rows are contiguous, so each step is a dot of two rows)
    for (int j = 0; j < m; ++j) {
        double* Lj = &A[(size_t) j * m];
        const double d = Lj[j] - dot(Lj, Lj, j);
        if (!(d > 0.0)) return false;
        Lj[j] = std::sqrt(d);
        const double inv = 1.0 / Lj[j];
        for (int i = j + 1; i < m; ++i) {
            double* Li = &A[(size_t) i * m];
            Li[j] = (Li[j] - dot(Li, Lj, j)) * inv;
        }
    }
    // L Y = C, then L^T W = Y (Y in W's rows)
    for (int i = 0; i < m; ++i) {
        const double* Li = &A[(size_t) i * m];
        double* Wi = W + (size_t) i * nz;
        std::memcpy(Wi, C + (size_t) i * nz, sizeof(double) * nz);
        for (int c = 0; c < i; ++c) {
            const double l = Li[c];
            const double* Wc = W + (size_t) c * nz;
            for (int z = 0; z < nz; ++z) Wi[z] -= l * Wc[z];
        }
        const double inv = 1.0 / Li[i];
        for (int z = 0; z < nz; ++z) Wi[z] *= inv;
    }
    for (int i = m - 1; i >= 0; --i) {
        double* Wi = W + (size_t) i * nz;
        for (int c = i + 1; c < m; ++c) {
            const double l = A[(size_t) c * m + i];
            const double* Wc = W + (size_t) c * nz;
            for (int z = 0; z < nz; ++z) Wi[z] -= l * Wc[z];
        }
        const double inv = 1.0 / A[(size_t) i * m + i];
        for (int z = 0; z < nz; ++z) Wi[z] *= inv;
    }
    return true;
}

}  // namespace basalt::core
