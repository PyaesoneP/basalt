// tests/models/qwen4exp/kernels/hc_fused_steps_parity.cpp - the fused read of each shape against its steps one after another:
// hc8_read, the router's product and top-k, and the 8-bit rows. Random matrices and rows, 1 to 8 tokens, with and without the
// pending write, the injection and the router: the same experts, and values within the rounding of sums taken in another
// order; the 8-bit rows are exactly those of the read's own values; a token's outputs are the same bits however many are
// read with it. Then a microbench line per shape and token count (--no-bench skips them). Exit 77 without a CUDA device
// that runs the fused read.
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = basalt::kernels;
using basalt::models::qwen4exp::Shape;

namespace {

constexpr int kStreams = 4, kMost = 8;
int failures = 0;

template <class T> T* on_card(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) std::printf("FAIL: no VRAM\n"), std::exit(1);
    cudaMemset(p, 0, n * sizeof(T));
    return static_cast<T*>(p);
}
template <class T> T* on_card(const std::vector<T>& v) {
    T* const p = on_card<T>(v.size());
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

/// What a read leaves, by name.
struct Out {
    float *streams, *low, *rms, *inject, *mixed, *normed, *logits, *share;
    int32_t* ids;
    uint8_t* blocks;
};
/// One of them, `each` bytes a token.
struct Part {
    const char* name;
    const void* p;
    size_t each;
    bool values;   // floats: close to the steps'; the others are equal
};

struct Read {
    Shape s;
    K::HcFusedArgs a;            // its matrices
    const float* rows = nullptr; // [kMost][hyper] before it
    size_t hyper() const { return (size_t) s.embd * kStreams; }

    Out room() const {
        const size_t n = kMost;
        return {on_card<float>(n * hyper()), on_card<float>(n * s.lr), on_card<float>(n * kStreams), on_card<float>(n * kStreams), on_card<float>(n * s.embd),
                on_card<float>(n * hyper()), on_card<float>(n * s.ne), on_card<float>(n * s.k), on_card<int32_t>(n * s.k), on_card<uint8_t>(n * s.embd / 32 * 36)};
    }
    std::vector<Part> parts(const Out& o, bool inject, bool routed) const {
        std::vector<Part> p{{"streams", o.streams, hyper() * 4, true}, {"low", o.low, (size_t) s.lr * 4, true}, {"rms", o.rms, kStreams * 4, true},
                            {"mixed", o.mixed, (size_t) s.embd * 4, true}};
        if (inject) p.push_back({"inject", o.inject, kStreams * 4, true});
        if (routed) p.insert(p.end(), {{"logits", o.logits, (size_t) s.ne * 4, true}, {"share", o.share, (size_t) s.k * 4, true}, {"ids", o.ids, (size_t) s.k * 4, false}});
        return p;
    }
    K::HcFusedArgs args(const Out& o, int n, bool apply, bool inject, bool routed) const {
        K::HcFusedArgs x = a;
        x.n_embd = s.embd, x.T = n, x.R = x.R_out = o.streams, x.apply = apply;
        x.lo = o.low, x.rs = o.rms, x.mixed = o.mixed, x.xn = o.normed;
        if (inject) x.inject_out = o.inject;
        else x.w_inject = nullptr, x.q_inject = nullptr, x.s_inject = nullptr;
        if (routed) x.logits = o.logits, x.ids = o.ids, x.weights = o.share;
        else x.w_router = nullptr;
        (routed ? x.xq_sh : x.xq) = o.blocks;   // (both as native_quantize_q8_1 writes them)
        return x;
    }
    void one_by_one(const K::HcFusedArgs& x, void* stream) const {
        K::hc8_read(x, s.embd, kStreams, s.lr, stream);
        if (x.w_router != nullptr) {
            K::bf16_gemv_fp32_mmvf_multi(x.mixed, s.embd, x.w_router, K::W16::Bf16, x.logits, s.ne, s.embd, s.ne, x.T, stream);
            K::router_top10(x.logits, x.T, s.ne, s.k, x.ids, x.weights, stream);
        }
        K::native_quantize_q8_1(x.mixed, x.xq != nullptr ? x.xq : x.xq_sh, s.embd, x.T, stream);
    }
};

Read random_read(const Shape& s) {
    std::mt19937 rng((unsigned) s.embd);
    std::normal_distribution<float> value(0.f, 1.f);
    const size_t hyper = (size_t) s.embd * kStreams;
    const auto floats = [&](size_t n, float scale, float at = 0.f) {
        std::vector<float> v(n);
        for (float& x : v) x = at + scale * value(rng);
        return on_card(v);
    };
    const auto matrix = [&](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (uint16_t& x : v) x = bf16(scale * value(rng));
        return on_card(v);
    };
    Read r{s, {}};
    r.rows = floats(kMost * hyper, 1.f);
    r.a.w_norm = floats(hyper, 0.3f, 1.f), r.a.bo_prev = floats((size_t) kMost * s.embd, 0.5f), r.a.inj_prev = floats((size_t) kMost * kStreams, 1.f);
    const auto held = [&](size_t rows, size_t cols, float scale, const uint16_t*& w, const int8_t*& q, const uint16_t*& scales) {
        w = matrix(rows * cols, scale);
        K::hc8_prepare(w, (int) rows, (int) cols);
        if (!K::hc8_lookup(w, &q, &scales)) std::printf("FAIL: no 8-bit copy\n"), std::exit(1);
    };
    held((size_t) s.lr, hyper, 0.02f, r.a.w_down, r.a.q_down, r.a.s_down);
    held(hyper, (size_t) s.lr, 0.05f, r.a.w_up, r.a.q_up, r.a.s_up);
    held(kStreams, hyper, 0.02f, r.a.w_inject, r.a.q_inject, r.a.s_inject);
    r.a.w_router = matrix((size_t) s.ne * s.embd, 0.05f);
    return r;
}

std::vector<uint8_t> bytes_of(const void* p, size_t n) {
    std::vector<uint8_t> v(n);
    cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost);
    return v;
}
std::vector<std::vector<uint8_t>> taken(const std::vector<Part>& parts, int tokens) {
    std::vector<std::vector<uint8_t>> v;
    for (const Part& p : parts) v.push_back(bytes_of(p.p, p.each * (size_t) tokens));
    return v;
}
/// The largest difference against the largest value.
double apart(const std::vector<uint8_t>& x, const std::vector<uint8_t>& y) {
    double most = 0, size = 0;
    for (size_t i = 0; i < x.size(); i += 4) {
        float a, b;
        std::memcpy(&a, &x[i], 4), std::memcpy(&b, &y[i], 4);
        most = std::max(most, std::fabs((double) a - b)), size = std::max(size, std::fabs((double) b));
        if (std::isnan(a)) return INFINITY;
    }
    return most / std::max(size, 1e-30);
}

void run(const Shape& s, cudaStream_t stream, bool bench) {
    const Read r = random_read(s);
    const Out fused = r.room(), steps = r.room();
    uint8_t* const own = on_card<uint8_t>((size_t) kMost * s.embd / 32 * 36);
    double most = 0;
    bool equal = true, alone = true, blocks = true;
    for (int mode = 0; mode < 8; ++mode) {
        const bool apply = mode & 1, inject = mode & 2, routed = mode & 4;
        const std::vector<Part> parts = r.parts(fused, inject, routed);
        std::vector<std::vector<uint8_t>> all;
        for (int n = kMost; n >= 1; --n) {
            for (const Out& o : {fused, steps}) cudaMemcpy(o.streams, r.rows, kMost * r.hyper() * 4, cudaMemcpyDeviceToDevice);
            K::hc_fused_read(r.args(fused, n, apply, inject, routed), stream);
            r.one_by_one(r.args(steps, n, apply, inject, routed), stream);
            K::native_quantize_q8_1(fused.mixed, own, s.embd, n, stream);
            cudaStreamSynchronize(stream);
            const auto got = taken(parts, n), want = taken(r.parts(steps, inject, routed), n);
            for (size_t i = 0; i < parts.size(); ++i) {
                if (parts[i].values) most = std::max(most, apart(got[i], want[i]));
                else equal = equal && got[i] == want[i];
                if (n == kMost) all.push_back(got[i]);
                alone = alone && std::equal(got[i].begin(), got[i].end(), all[i].begin());
            }
            const size_t of_blocks = (size_t) n * s.embd / 32 * 36;
            blocks = blocks && bytes_of(fused.blocks, of_blocks) == bytes_of(own, of_blocks);
        }
    }
    const bool ok = most < 1e-5 && equal && alone && blocks;
    std::printf("%d wide: %.1e at most from its steps, experts %s, a token alone %s, 8-bit rows %s\n", s.embd, most, equal ? "equal" : "DIFFER",
                alone ? "bitwise" : "DIFFERS", blocks ? "bitwise" : "DIFFER");
    failures += !ok;
    if (!bench) return;
    cudaEvent_t from, to;
    cudaEventCreate(&from), cudaEventCreate(&to);
    constexpr int kTimes = 400;
    const auto us = [&](auto&& f) {
        for (int i = 0; i < 20; ++i) f();
        cudaEventRecord(from, stream);
        for (int i = 0; i < kTimes; ++i) f();
        cudaEventRecord(to, stream);
        cudaEventSynchronize(to);
        float ms = 0;
        cudaEventElapsedTime(&ms, from, to);
        return ms * 1000 / kTimes;
    };
    const double mb = ((double) r.hyper() * s.lr * 2 + (double) r.hyper() * kStreams + (double) s.ne * s.embd * 2) / 1e6;
    for (const int n : {1, 2, 4, 8}) {
        const K::HcFusedArgs f = r.args(fused, n, true, true, true), t = r.args(steps, n, true, true, true);
        const double one = us([&] { K::hc_fused_read(f, stream); }), many = us([&] { r.one_by_one(t, stream); });
        std::printf("  microbench: %d tokens: fused %.1f us (%.0f GB/s of %.1f MB), its steps %.1f us\n", n, one, mb / one * 1000, mb, many);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    const bool bench = argc < 2 || std::string(argv[1]) != "--no-bench";
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    for (const Shape& s : basalt::models::qwen4exp::kShapes) {
        if (!K::hc_fused_supported(s.embd)) return 77;
        run(s, stream, bench);
    }
    std::printf("hc_fused_steps_parity: %s\n", failures ? "FAILED" : "ok");
    return failures != 0;
}
