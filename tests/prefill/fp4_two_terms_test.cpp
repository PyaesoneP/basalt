// fp4_two_terms_test - a batch of NVFP4 experts on the FP4 tensor cores with their activations as two FP4 terms
// (moe_fp4.hpp), as prompt chunks run it: the rows' tokens to codes, gate/up with the SwiGLU, H to codes, down. At each
// covered size, on synthetic experts whose sub-block scales span 13 binades:
//   - the hidden values and the output follow the same math in double on unrounded activations;
//   - a row's output is the same bits whatever batch, tile and neighbours it has;
//   - a zero token stays zero, and a small or a large one follows the reference as closely;
//   - nothing is written past the batch's rows.
// Then a microbench line per size (--no-bench skips it). Exit 77 without a CUDA device.
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace fp4 = basalt::prefill::fp4;

constexpr int kExperts = 16;
constexpr float kPast = -12345.0f;
int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok" : "FAIL", what.c_str());
    failures += !ok;
}
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template <class T> struct OnCard {
    T* p = nullptr;
    size_t n;
    explicit OnCard(size_t count) : n(count) { ck(cudaMalloc((void**) &p, n * sizeof(T))); }
    explicit OnCard(const std::vector<T>& v) : OnCard(v.size()) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    ~OnCard() { cudaFree(p); }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;
    std::vector<T> host() const {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Size {
    int width, ff;
    size_t row(int cols) const { return ggml_row_size(GGML_TYPE_NVFP4, cols); }
    size_t down_at() const { return 2 * (size_t) ff * row(width); }
    size_t tail_at() const { return down_at() + (size_t) width * row(ff); }
    size_t bytes() const { return tail_at() + 16; }
};

/// [gate | up | down | tail], and the same values widened.
struct Expert {
    std::vector<uint8_t> blob;
    std::vector<float> up, down;
    float tail[4];
};

Expert make_expert(const Size& z, std::mt19937& rng) {
    const ggml_type_traits* const t = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::normal_distribution<float> value(0.f, 1.f);
    std::uniform_real_distribution<float> binade(-10.f, 3.f), scale(0.004f, 0.03f);
    Expert e{std::vector<uint8_t>(z.bytes()), std::vector<float>(2 * (size_t) z.ff * z.width), std::vector<float>((size_t) z.width * z.ff), {}};
    std::vector<float> row((size_t) std::max(z.width, z.ff));
    const auto fill = [&](size_t at, int rows, int cols, std::vector<float>& wide) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; c += 16) {
                const float m = std::exp2(binade(rng));
                for (int j = 0; j < 16; ++j) row[(size_t) (c + j)] = value(rng) * m;
            }
            uint8_t* const to = e.blob.data() + at + (size_t) r * z.row(cols);
            t->from_float_ref(row.data(), to, cols);
            t->to_float(to, wide.data() + (size_t) r * cols, cols);
        }
    };
    fill(0, 2 * z.ff, z.width, e.up), fill(z.down_at(), z.width, z.ff, e.down);
    for (int i = 0; i < 3; ++i) e.tail[i] = scale(rng);
    e.tail[3] = 0.f;
    std::memcpy(e.blob.data() + z.tail_at(), e.tail, 16);
    return e;
}

struct Case {
    Size z;
    std::vector<Expert> experts;
    int tokens;
    std::vector<float> x;   // [tokens][width]
};

/// Rows [bounds[j], bounds[j + 1]) read the tokens `ids` with expert `which[j]`.
struct Batch {
    std::vector<int32_t> which, bounds, ids;
    int rows() const { return bounds.back(); }
};

struct Result {
    std::vector<float> hidden, out;
};

class Runner {
public:
    explicit Runner(const Case& c) : c_(c), x_(c.x), codes_(fp4::token_bytes(c.tokens, 2 * c.z.width)), scales_((size_t) c.tokens) {
        for (const Expert& e : c.experts) blobs_.push_back(std::make_unique<OnCard<uint8_t>>(e.blob));
    }

    /// The whole batch `times` times; ms of the fastest.
    double run(const Batch& b, Result* r, int times = 1) {
        const int64_t rows = b.rows(), n = (int64_t) b.which.size();
        const Size& z = c_.z;
        std::vector<unsigned long long> at;
        for (const int32_t e : b.which) at.push_back((unsigned long long) blobs_[(size_t) e]->p);
        OnCard<unsigned long long> blob_at(at);
        OnCard<int32_t> bounds(b.bounds), ids(b.ids), tiles((size_t) n + 1), blocks((size_t) n + 1);
        OnCard<uint16_t> hidden((size_t) (rows + 1) * z.ff);
        OnCard<float> out(std::vector<float>((size_t) (rows + 1) * z.width, kPast)), hidden_scales(fp4::scale_count(rows, (int) n));
        OnCard<uint8_t> hidden_codes(fp4::a4_bytes(rows, 2 * z.ff, (int) n));
        fp4::Product up;
        up.n = (int) n, up.blobs = blob_at.p, up.blk_off = blocks.p, up.blocks = fp4::max_blocks(rows, (int) n), up.two = true;
        up.bounds = bounds.p, up.tail_off = z.tail_at();
        fp4::Product down = up;
        up.w_rows = 2 * z.ff, up.w_cols = z.width, up.swiglu = true, up.a4 = codes_.p, up.gs = scales_.p, up.ids = ids.p, up.tokens = c_.tokens;
        up.dst_f16 = hidden.p, up.ld_dst = z.ff;
        down.w_off = z.down_at(), down.w_rows = z.width, down.w_cols = z.ff, down.a4 = hidden_codes.p, down.gs = hidden_scales.p, down.tile_off = tiles.p;
        down.dst = out.p, down.ld_dst = z.width;
        double best = 1e30;
        for (int i = 0; i < times; ++i) {
            cudaEvent_t from, to;
            ck(cudaEventCreate(&from)), ck(cudaEventCreate(&to));
            ck(cudaEventRecord(from));
            fp4::quantize_tokens(x_.p, c_.tokens, z.width, z.width, codes_.p, scales_.p, nullptr, true);
            fp4::plan_blocks(bounds.p, (int) n, tiles.p, blocks.p, nullptr);
            fp4::run(up, nullptr);
            fp4::quantize_f16(hidden.p, bounds.p, tiles.p, (int) n, hidden_codes.p, hidden_scales.p, z.ff, z.ff, rows, nullptr);
            fp4::run(down, nullptr);
            ck(cudaEventRecord(to)), ck(cudaEventSynchronize(to));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, from, to));
            best = std::min(best, (double) ms);
            cudaEventDestroy(from), cudaEventDestroy(to);
        }
        if (r != nullptr) {
            r->out = out.host();
            for (const uint16_t h : hidden.host()) r->hidden.push_back(ggml_fp16_to_fp32(h));
        }
        return best;
    }

private:
    const Case& c_;
    OnCard<float> x_;
    std::vector<std::unique_ptr<OnCard<uint8_t>>> blobs_;
    OnCard<uint8_t> codes_;
    OnCard<float> scales_;
};

void in_parallel(int n, const std::function<void(int)>& f) {
    const int workers = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> t;
    for (int w = 0; w < workers; ++w)
        t.emplace_back([&, w] { for (int i = w; i < n; i += workers) f(i); });
    for (std::thread& i : t) i.join();
}

/// The batch in double, no activation rounded.
Result reference(const Case& c, const Batch& b) {
    const Size& z = c.z;
    Result r{std::vector<float>((size_t) b.rows() * z.ff), std::vector<float>((size_t) b.rows() * z.width)};
    in_parallel(b.rows(), [&](int row) {
        const size_t j = (size_t) (std::upper_bound(b.bounds.begin(), b.bounds.end(), row) - b.bounds.begin()) - 1;
        const Expert& e = c.experts[(size_t) b.which[j]];
        const float* const x = c.x.data() + (size_t) b.ids[(size_t) row] * z.width;
        const auto dot = [&](const float* w, const auto* v, int n) {
            double s = 0;
            for (int i = 0; i < n; ++i) s += (double) w[i] * (double) v[i];
            return s;
        };
        std::vector<double> h((size_t) z.ff);
        for (int f = 0; f < z.ff; ++f) {
            const double g = dot(e.up.data() + (size_t) f * z.width, x, z.width) * e.tail[0];
            const double u = dot(e.up.data() + (size_t) (z.ff + f) * z.width, x, z.width) * e.tail[1];
            h[(size_t) f] = g / (1 + std::exp(-g)) * u * e.tail[2];
            r.hidden[(size_t) row * z.ff + f] = (float) h[(size_t) f];
        }
        for (int o = 0; o < z.width; ++o) r.out[(size_t) row * z.width + o] = (float) dot(e.down.data() + (size_t) o * z.ff, h.data(), z.ff);
    });
    return r;
}

/// The rows' error against their own size, root mean square over all of them.
double apart(const std::vector<float>& got, const std::vector<float>& want, int cols, int rows) {
    double sum = 0;
    int counted = 0;
    for (int r = 0; r < rows; ++r) {
        double d = 0, w = 0;
        for (int i = 0; i < cols; ++i) {
            const double a = got[(size_t) r * cols + i], b = want[(size_t) r * cols + i];
            d += (a - b) * (a - b), w += b * b;
        }
        if (w > 0) sum += d / w, ++counted;
        else if (d > 0) return 1e9;   // a zero row is to stay zero
    }
    return std::sqrt(sum / std::max(counted, 1));
}

void run(const Size& z, bool bench) {
    std::printf("%d wide, %d hidden\n", z.width, z.ff);
    std::mt19937 rng((unsigned) z.width);
    Case c{z, {}, 600, {}};
    std::vector<Expert> made((size_t) kExperts);
    in_parallel(kExperts, [&](int i) {
        std::mt19937 own(1000u + (unsigned) i);
        made[(size_t) i] = make_expert(z, own);
    });
    c.experts = std::move(made);
    std::normal_distribution<float> value(0.f, 1.f);
    std::uniform_real_distribution<float> binade(-3.f, 3.f);
    for (int t = 0; t < c.tokens; ++t) {
        const float all = t == 1 ? 0.f : t == 2 ? 0x1p-2f : t == 3 ? 0x1p6f : 1.f;
        for (int i = 0; i < z.width; i += 16) {
            const float m = std::exp2(binade(rng)) * all;
            for (int j = 0; j < 16; ++j) c.x.push_back(value(rng) * m);
        }
    }
    Runner card(c);

    // experts of one row, of a tile's and of many; the zero token is among the last one's
    Batch b;
    b.bounds = {0};
    const int counts[kExperts] = {1, 2, 15, 16, 17, 31, 33, 1, 64, 100, 5, 7, 128, 130, 3, 40};
    std::uniform_int_distribution<int> token(4, c.tokens - 1);
    for (int j = 0; j < kExperts; ++j) {
        b.which.push_back(j);
        for (int r = 0; r < counts[j]; ++r) b.ids.push_back(j == kExperts - 1 && r == 1 ? 1 : token(rng));
        b.bounds.push_back(b.bounds.back() + counts[j]);
    }
    Result got;
    card.run(b, &got);
    const Result want = reference(c, b);
    const double hidden = apart(got.hidden, want.hidden, z.ff, b.rows()), out = apart(got.out, want.out, z.width, b.rows());
    std::printf("  hidden values %.5f from the unrounded, output %.5f\n", hidden, out);
    check(hidden < 0.02 && out < 0.02, "a batch follows the math without rounded activations");
    check(std::all_of(got.out.end() - z.width, got.out.end(), [](float v) { return v == kPast; }), "nothing is written past its rows");

    // the same rows one at a time and among others
    bool same = true;
    for (const int j : {0, 4, 9, 13}) {
        const int first = b.bounds[(size_t) j], count = b.bounds[(size_t) j + 1] - first, shift = 5;
        Batch other{{(j + 3) % kExperts, j}, {0, 9, 9 + count}, std::vector<int32_t>(9, 5)};
        for (int r = 0; r < count; ++r) other.ids.push_back(b.ids[(size_t) (first + (r + shift) % count)]);
        Result again;
        card.run(other, &again);
        for (int r = 0; r < count; ++r)
            same = same && std::memcmp(again.out.data() + (size_t) (9 + r) * z.width, got.out.data() + (size_t) (first + (r + shift) % count) * z.width,
                                       (size_t) z.width * 4) == 0;
    }
    check(same, "a row's bits do not depend on its batch, tile or neighbours");

    const Batch scaled{{2}, {0, 2}, {2, 3}};
    Result far;
    card.run(scaled, &far);
    check(apart(far.out, reference(c, scaled).out, z.width, 2) < 0.03, "a small and a large token follow it too");

    if (!bench) return;
    Batch large;
    large.bounds = {0};
    for (int j = 0; j < kExperts; ++j) {
        large.which.push_back(j), large.bounds.push_back(large.bounds.back() + 600);
        for (int r = 0; r < 600; ++r) large.ids.push_back(token(rng));
    }
    const double ms = card.run(large, nullptr, 20), flops = 2.0 * large.rows() * 3.0 * z.width * z.ff;
    std::printf("  microbench: %d rows over %d experts in %.0f us, %.1f TFLOP/s\n", large.rows(), kExperts, ms * 1000, flops / ms / 1e9);
}

}  // namespace

int main(int argc, char** argv) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    try {
        const bool bench = argc < 2 || std::string(argv[1]) != "--no-bench";
        for (const Size z : {Size{2560, 640}, Size{2048, 512}}) run(z, bench);
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    std::printf("%s\n", failures == 0 ? "ok" : "FAILED");
    return failures != 0;
}
