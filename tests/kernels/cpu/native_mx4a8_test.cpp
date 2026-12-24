// tests/kernels/cpu/native_mx4a8_test.cpp - the gateless MXFP4 x MXFP8 native expert (NativeFmt::mx4a8), Mistral 5's
// routed expert shape (768 -> 4096 -> 768, ReLU^2 capped at 16):
//   - native_gu_rows against an FP64 up product over the decoded weights and the MXFP8-rounded x, then the reference's
//     capped ReLU^2 (the clamp rounded to BF16): the BF16 rounding may land the other way when the product's fp32 sum
//     differs from FP64, which the test counts and bounds to one BF16 step;
//   - native_down_rows against an FP64 product over the same intermediate;
//   - a token alone (and in two row halves) the same bits as in a call of MAXT tokens;
//   - the pool's fused batch (run_split_multi_native) the same bits as the direct calls;
//   - microbench lines: one expert on one thread, a decode layer's 10 experts on the pool.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

constexpr int H = 768, FF = 4096;
constexpr float kCap = 16.f;
const double kv[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

// MXFP4 rows [rows][k] with scales 2^-9..2^-4 (the release's experts sit there), and their decoded values.
void random_rows(int rows, int k, std::mt19937& rng, uint8_t* w, std::vector<double>& val) {
    std::uniform_int_distribution<int> code(0, 15), sc(127 - 9, 127 - 4);
    val.assign((size_t) rows * k, 0.0);
    const size_t row_bytes = (size_t) k / 32 * 17;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < k / 32; ++b) {
            uint8_t* blk = w + (size_t) r * row_bytes + (size_t) b * 17;
            blk[0] = (uint8_t) sc(rng);
            const double s = std::ldexp(1.0, blk[0] - 127);
            for (int j = 0; j < 16; ++j) {
                const int lo = code(rng), hi = code(rng);
                blk[1 + j] = (uint8_t) (lo | (hi << 4));
                val[(size_t) r * k + b * 32 + j] = (lo & 8 ? -1 : 1) * kv[lo & 7] * s;
                val[(size_t) r * k + b * 32 + 16 + j] = (hi & 8 ? -1 : 1) * kv[hi & 7] * s;
            }
        }
}

float bf16_rn(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    b += 0x7FFFu + ((b >> 16) & 1u);
    b &= 0xFFFF0000u;
    std::memcpy(&v, &b, 4);
    return v;
}

float relu2(float u) {
    const float v = std::max(bf16_rn(kCap * std::tanh(u / kCap)), 0.f);
    return v * v;
}

struct Expert {
    std::vector<uint8_t> blob;
    std::vector<double> up, down;   // decoded [FF][H], [H][FF]
};

Expert make_expert(const cpu::NativeFmt& f, std::mt19937& rng) {
    Expert e;
    e.blob.assign(f.bytes, 0);
    random_rows(FF, H, rng, e.blob.data() + f.up_off, e.up);
    random_rows(H, FF, rng, e.blob.data() + f.down_off, e.down);
    return e;
}

// x -> act, ff, hq, out for nt tokens through the direct calls
void direct(const cpu::NativeFmt& f, const uint8_t* blob, const std::vector<float>& x, int nt, std::vector<float>& act,
            std::vector<float>& ff, std::vector<float>& hq, std::vector<float>& out) {
    act.assign((size_t) nt * H, 0.f);
    ff.assign((size_t) nt * FF, 0.f);
    hq.assign((size_t) nt * FF, 0.f);
    out.assign((size_t) nt * H, 0.f);
    const void* ap[cpu::MAXT];
    const void* hp[cpu::MAXT];
    float* fp[cpu::MAXT];
    float* op[cpu::MAXT];
    for (int t = 0; t < nt; ++t) {
        cpu::native_quant_act(f, x.data() + (size_t) t * H, act.data() + (size_t) t * H);
        ap[t] = act.data() + (size_t) t * H;
        fp[t] = ff.data() + (size_t) t * FF;
        hp[t] = hq.data() + (size_t) t * FF;
        op[t] = out.data() + (size_t) t * H;
    }
    cpu::native_gu_rows(f, blob, ap, nt, fp, 0, FF);
    for (int t = 0; t < nt; ++t) cpu::native_quant_h(f, fp[t], hq.data() + (size_t) t * FF);
    cpu::native_down_rows(f, blob, hp, nt, op, 0, H);
}

std::vector<float> hidden_rows(int nt, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> binade(-3, 3);
    std::vector<float> x((size_t) nt * H);
    for (int t = 0; t < nt; ++t) {
        const float s = std::ldexp(1.0f, binade(rng));
        for (int i = 0; i < H; ++i) x[(size_t) t * H + i] = nd(rng) * s;
    }
    return x;
}

}  // namespace

int main() {
    if (!cpu::cpu_avx2_ok()) {
        std::printf("native_mx4a8_test: no AVX2 on this CPU, skipped\n");
        return 77;
    }
    cpu::NativeFmt f;
    std::string err;
    expect(cpu::native_fmt_mxfp4_mx8(H, FF, kCap, f, err), "native_fmt_mxfp4_mx8 takes Mistral 5's expert");
    expect(f.mx4a8 && f.gu_row == 0 && f.up_off == 0 && f.up_row == (size_t) H / 32 * 17 &&
               f.down_off == (size_t) FF * H / 32 * 17 && f.bytes == 2 * (size_t) FF * H / 32 * 17,
           "the gateless layout [up | down]");
    cpu::NativeFmt bad;
    expect(!cpu::native_fmt_mxfp4_mx8(H, 8192, kCap, bad, err), "an intermediate past the pool's buffers is refused");
    expect(!cpu::native_fmt_mxfp4_mx8(H, FF, 0.f, bad, err), "a layer without its cap is refused");

    std::mt19937 rng(7);
    const Expert e = make_expert(f, rng);
    constexpr int NT = cpu::MAXT;
    const std::vector<float> x = hidden_rows(NT, rng);
    std::vector<float> act, ff, hq, out;
    direct(f, e.blob.data(), x, NT, act, ff, hq, out);

    // up and the capped ReLU^2 against FP64
    size_t flips = 0;
    double worst_flip = 0.0;
    bool exact_elsewhere = true;
    for (int t = 0; t < NT; ++t)
        for (int r = 0; r < FF; ++r) {
            double u = 0.0;
            for (int i = 0; i < H; ++i) u += e.up[(size_t) r * H + i] * act[(size_t) t * H + i];
            const float want = relu2((float) u), got = ff[(size_t) t * FF + r];
            if (got == want) continue;
            // the fp32 sum and the FP64 one round to BF16 on two sides: one BF16 step of the clamp apart
            const float v = std::max(bf16_rn(kCap * std::tanh((float) u / kCap)), 0.f);
            const double step = std::ldexp(1.0, std::ilogb(std::max(v, 1e-30f)) - 7);
            const double d = std::fabs(std::sqrt((double) got) - std::sqrt((double) want));
            worst_flip = std::max(worst_flip, d / step);
            if (d > step * 1.0001) exact_elsewhere = false;
            ++flips;
        }
    expect(exact_elsewhere, "native_gu_rows: the capped ReLU^2 of the FP64 product, or one BF16 step from it");
    expect(flips * 1000 < (size_t) NT * FF, "native_gu_rows: BF16 flips under 0.1%");
    std::printf("native_gu_rows: %zu of %d values one BF16 step from the FP64 product's (worst %.2f steps), the rest the "
                "same bits\n", flips, NT * FF, worst_flip);

    // down against FP64 over the kernel's own intermediate
    double worst = 0.0;
    for (int t = 0; t < NT; ++t)
        for (int r = 0; r < H; ++r) {
            double s = 0.0, m = 0.0;
            for (int i = 0; i < FF; ++i) {
                const double p = e.down[(size_t) r * FF + i] * hq[(size_t) t * FF + i];
                s += p, m += std::fabs(p);
            }
            if (m > 0) worst = std::max(worst, std::fabs(out[(size_t) t * H + r] - s) / m);
        }
    expect(worst < 1e-6, "native_down_rows against FP64");
    std::printf("native_down_rows: worst %.2e of FP64 (relative to sum |w h|)\n", worst);

    // a token alone, in two row halves: the same bits
    bool same = true;
    for (int t = 0; t < NT; ++t) {
        const void* ap[1] = {act.data() + (size_t) t * H};
        const void* hp[1] = {hq.data() + (size_t) t * FF};
        std::vector<float> f1(FF), o1(H);
        float* fp[1] = {f1.data()};
        float* op[1] = {o1.data()};
        cpu::native_gu_rows(f, e.blob.data(), ap, 1, fp, 0, FF / 2);
        cpu::native_gu_rows(f, e.blob.data(), ap, 1, fp, FF / 2, FF);
        cpu::native_down_rows(f, e.blob.data(), hp, 1, op, 0, 100);
        cpu::native_down_rows(f, e.blob.data(), hp, 1, op, 100, H);
        same = same && std::memcmp(f1.data(), ff.data() + (size_t) t * FF, FF * 4) == 0 &&
               std::memcmp(o1.data(), out.data() + (size_t) t * H, H * 4) == 0;
    }
    expect(same, "a token alone the same bits");
    std::printf("token independence: a token alone, in two row halves, the same bits %s\n", same ? "ok" : "NO");

    // the pool's fused batch: 10 experts (a decode layer's top-10), 1 and MAXT tokens, against the direct calls
    constexpr int NE = 10;
    std::vector<Expert> ex;
    for (int i = 0; i < NE; ++i) ex.push_back(make_expert(f, rng));
    const int workers = (int) std::max(1u, std::thread::hardware_concurrency()) - 1;
    cpu::ExpertPool pool(workers);
    bool pool_same = true;
    for (int nt : {1, NT}) {
        std::vector<std::vector<float>> want(NE), got(NE, std::vector<float>((size_t) nt * H));
        std::vector<cpu::ExpertJobMulti> jobs(NE);
        for (int i = 0; i < NE; ++i) {
            std::vector<float> a2, f2, h2;
            direct(f, ex[(size_t) i].blob.data(), x, nt, a2, f2, h2, want[(size_t) i]);
            jobs[(size_t) i].blob = ex[(size_t) i].blob.data();
            jobs[(size_t) i].nt = nt;
            for (int t = 0; t < nt; ++t) {
                jobs[(size_t) i].nact[t] = act.data() + (size_t) t * H;
                jobs[(size_t) i].out[t] = got[(size_t) i].data() + (size_t) t * H;
            }
        }
        pool.run_split_multi_native(f, jobs.data(), NE);
        for (int i = 0; i < NE; ++i) pool_same = pool_same && got[(size_t) i] == want[(size_t) i];
    }
    expect(pool_same, "the pool's fused batch the same bits as the direct calls");
    std::printf("pool (%d workers): 10 experts at 1 and %d tokens, the same bits as the direct calls %s\n", workers, NT,
                pool_same ? "ok" : "NO");

    // microbench
    {
        const int iters = 100;
        std::vector<float> a2, f2, h2, o2;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) direct(f, e.blob.data(), x, 1, a2, f2, h2, o2);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("bench one expert, 1 token, one thread: %.1f us, %.2f GB/s of weights\n", us, (double) f.bytes / us / 1e3);
    }
    for (int nt : {1, 4}) {
        std::vector<std::vector<float>> got(NE, std::vector<float>((size_t) nt * H));
        std::vector<cpu::ExpertJobMulti> jobs(NE);
        for (int i = 0; i < NE; ++i) {
            jobs[(size_t) i].blob = ex[(size_t) i].blob.data();
            jobs[(size_t) i].nt = nt;
            for (int t = 0; t < nt; ++t) {
                jobs[(size_t) i].nact[t] = act.data() + (size_t) t * H;
                jobs[(size_t) i].out[t] = got[(size_t) i].data() + (size_t) t * H;
            }
        }
        const int iters = 200;
        pool.run_split_multi_native(f, jobs.data(), NE);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) pool.run_split_multi_native(f, jobs.data(), NE);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("bench pool, 10 experts (%.1f MB, repeated: held in L2 + L3, the compute rate, not DRAM's), %d token(s): %.1f us, %.1f GB/s\n",
                    NE * f.bytes / 1e6, nt, us, NE * (double) f.bytes / us / 1e3);
    }

    if (failures) {
        std::printf("native_mx4a8_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("native_mx4a8_test: ok\n");
    return 0;
}
