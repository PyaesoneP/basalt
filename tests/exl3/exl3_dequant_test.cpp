// tests/exl3/exl3_dequant_test.cpp - an EXL3 expert unpacked for the prompt path in one launch.
//
//     build/exl3_dequant_test [--bench]
//
// dequant_expert_f16 writes an expert's gate and up rows interleaved and its down rows in one launch.  Every value must
// be bitwise what dequant_rows gives for each matrix alone.  Synthetic experts at Flash-Next's geometry (any trellis
// state is a valid weight), at whole and half bits a weight.  `--bench` times the launch against the three matrices and
// two interleaving copies one after another.
#include "basalt/kernels/exl3_native.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace x3n = basalt::kernels::exl3n;

namespace {

constexpr int H = basalt::kernels::cpu::H, FF = basalt::kernels::cpu::FF;

struct Expert {
    size_t suh[3], svh[3], tr[3];
    uint8_t* blob = nullptr;     // [gate | up | down], a role suh, svh, trellis
    uint8_t* alone[3] = {};      // each matrix as a blob of its own (pack_host)
};
int in_of(int r) { return r < 2 ? H : FF; }
int out_of(int r) { return r < 2 ? FF : H; }

uint8_t* to_card(const std::vector<uint8_t>& b) {
    void* p = nullptr;
    if (cudaMalloc(&p, b.size()) != cudaSuccess || cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return nullptr;
    return (uint8_t*) p;
}

bool make(int t, uint64_t seed, Expert& e) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> blob;
    for (int r = 0; r < 3; ++r) {
        const int k = in_of(r), n = out_of(r);
        std::vector<uint16_t> su((size_t) k), sv((size_t) n);
        for (uint16_t& v : su) v = (uint16_t) (0x3800 | (rng() & 0x83ff));   // FP16 scales of either sign
        for (uint16_t& v : sv) v = (uint16_t) (0x3800 | (rng() & 0x83ff));
        std::vector<uint8_t> tr(x3n::trellis_bytes(t, k, n));
        for (uint8_t& v : tr) v = (uint8_t) rng();
        const auto put = [&](const void* p, size_t bytes) {
            blob.resize((blob.size() + 255) / 256 * 256);
            const size_t at = blob.size();
            blob.resize(at + bytes);
            std::memcpy(blob.data() + at, p, bytes);
            return at;
        };
        e.suh[r] = put(su.data(), su.size() * 2);
        e.svh[r] = put(sv.data(), sv.size() * 2);
        e.tr[r] = put(tr.data(), tr.size());
        std::vector<uint8_t> one(x3n::blob_layout(t, k, n).bytes);
        x3n::pack_host(t, k, n, tr.data(), su.data(), sv.data(), one.data());
        if ((e.alone[r] = to_card(one)) == nullptr) return false;
    }
    return (e.blob = to_card(blob)) != nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 || !x3n::enabled()) {
        std::printf("exl3_dequant_test SKIPPED: no device, or built without EXL3\n");
        return 77;
    }
    const size_t gu_n = (size_t) 2 * FF * H, d_n = (size_t) FF * H;
    uint16_t *gu = nullptr, *d = nullptr, *one = nullptr;
    cudaStream_t st = nullptr;
    if (cudaMalloc(&gu, gu_n * 2) != cudaSuccess || cudaMalloc(&d, d_n * 2) != cudaSuccess ||
        cudaMalloc(&one, d_n * 2) != cudaSuccess || cudaStreamCreate(&st) != cudaSuccess) {
        std::printf("exl3_dequant_test: no VRAM\n");
        return 1;
    }
    int bad = 0;
    std::vector<uint16_t> got_gu(gu_n), got_d(d_n), want(d_n);
    Expert e;
    for (int t : {162, 163, 164, 165, 166, 167, 168, 170, 172, 176}) {
        if (!make(t, 100 + (uint64_t) t, e)) return 1;
        cudaMemset(gu, 0x5a, gu_n * 2);
        cudaMemset(d, 0x5a, d_n * 2);
        x3n::dequant_expert_f16(t, e.suh, e.svh, e.tr, e.blob, H, FF, gu, d, st);
        cudaMemcpyAsync(got_gu.data(), gu, gu_n * 2, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(got_d.data(), d, d_n * 2, cudaMemcpyDeviceToHost, st);
        size_t diff = 0, zeros = 0;
        for (int r = 0; r < 3; ++r) {
            const int k = in_of(r), n = out_of(r);
            x3n::dequant_rows(t, e.alone[r], one, false, k, n, 0, n, st);
            cudaMemcpyAsync(want.data(), one, d_n * 2, cudaMemcpyDeviceToHost, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) return 1;
            for (int c = 0; c < n; ++c) {
                const uint16_t* g = r < 2 ? got_gu.data() + (size_t) (2 * c + r) * k : got_d.data() + (size_t) c * k;
                for (int i = 0; i < k; ++i) {
                    diff += g[i] != want[(size_t) c * k + i];
                    zeros += (g[i] & 0x7fff) == 0;
                }
            }
        }
        std::printf("exl3_dequant_test: type %d: %zu of %zu values differ (%zu zeros)\n", t, diff, 3 * d_n, zeros);
        bad += diff != 0 || zeros > d_n;
        if (t == 168 && argc > 1 && std::string(argv[1]) == "--bench") {
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            const auto time = [&](auto&& f) {
                float ms = 0;
                for (int pass = 0; pass < 2; ++pass) {   // the first warms up
                    cudaEventRecord(a, st);
                    for (int i = 0; i < 2000; ++i) f();
                    cudaEventRecord(b, st);
                    cudaEventSynchronize(b);
                    cudaEventElapsedTime(&ms, a, b);
                }
                return ms / 2000 * 1000;
            };
            for (int rep = 0; rep < 3; ++rep) {
                const float apart = time([&] {
                    for (int r = 0; r < 2; ++r) {
                        x3n::dequant_rows(t, e.alone[r], one, false, H, FF, 0, FF, st);
                        cudaMemcpy2DAsync(gu + (size_t) r * H, (size_t) 4 * H, one, (size_t) 2 * H, (size_t) 2 * H, FF,
                                          cudaMemcpyDeviceToDevice, st);
                    }
                    x3n::dequant_rows(t, e.alone[2], d, false, FF, H, 0, H, st);
                });
                const float set = time([&] { x3n::dequant_expert_f16(t, e.suh, e.svh, e.tr, e.blob, H, FF, gu, d, st); });
                std::printf("  an expert: %.1f us in five steps, %.1f us in one launch\n", apart, set);
            }
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }
        for (uint8_t* p : {e.blob, e.alone[0], e.alone[1], e.alone[2]}) cudaFree(p);
    }
    return bad == 0 && cudaGetLastError() == cudaSuccess ? 0 : 1;
}
