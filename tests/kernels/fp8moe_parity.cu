// tests/kernels/fp8moe_parity.cu - the routed experts of a decode window (moe_decode_gpu) against a double-precision
// reference. Random experts at the 35B shape and the Flash-Next shape. With a path argument, the 35B shape runs instead on
// the first 16 expert blobs of that file (the blob layout: codes, then the fp32 scale grids), such as a checkpoint's own.
#include "basalt/kernels/fp8block.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels::fp8b;

namespace {

int g_failures = 0;

void report(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

#define CUDA_OK(call)                                                                          \
    do {                                                                                       \
        cudaError_t err_ = (call);                                                             \
        if (err_ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            std::exit(2);                                                                      \
        }                                                                                      \
    } while (0)

// E4M3 from its definition, in double, for all 256 codes (the NaN codes are never used).
void e4m3_table(double (&t)[256]) {
    for (int b = 0; b < 256; ++b) {
        const int e = (b >> 3) & 0xF, m = b & 7;
        const double v = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
        t[b] = (b & 0x80) ? -v : v;
    }
}

// One expert: its blob (codes, then the fp32 scale grids) and the same scales as floats: gate, up, down.
struct Expert {
    std::vector<uint8_t> blob;
    std::vector<float> scale;
};

size_t grid_count(int64_t H, int64_t FF) {
    return (size_t) (2 * (FF / 128) * (H / 128) + (H / 128) * (FF / 128));
}

void random_expert(Expert& ex, int64_t H, int64_t FF, std::mt19937& rng) {
    std::uniform_int_distribution<int> any_byte(0, 255);
    std::uniform_real_distribution<float> unit(0.5f, 1.5f);
    ex.blob.assign(moe_blob_bytes(H, FF), 0);
    ex.scale.assign(grid_count(H, FF), 0.f);
    for (size_t i = 0; i < 3 * (size_t) H * FF; ++i) {
        int b = any_byte(rng);
        if ((b & 0x7F) == 0x7F) b = 0x7E;   // NaN codes do not occur in a checkpoint
        ex.blob[i] = (uint8_t) b;
    }
    for (auto& s : ex.scale) s = 0.01f * unit(rng);
    std::memcpy(ex.blob.data() + 3 * (size_t) H * FF, ex.scale.data(), ex.scale.size() * sizeof(float));
}

// The first `count` expert blobs of a file written in the blob layout.
bool load_blobs(const char* path, int64_t H, int64_t FF, int count, std::vector<Expert>& out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    const size_t eb = moe_blob_bytes(H, FF);
    out.assign((size_t) count, Expert{});
    bool ok = true;
    for (int e = 0; e < count && ok; ++e) {
        out[(size_t) e].blob.resize(eb);
        ok = std::fread(out[(size_t) e].blob.data(), 1, eb, f) == eb;
        out[(size_t) e].scale.resize(grid_count(H, FF));
        std::memcpy(out[(size_t) e].scale.data(), out[(size_t) e].blob.data() + 3 * (size_t) H * FF,
                    out[(size_t) e].scale.size() * sizeof(float));
    }
    std::fclose(f);
    return ok;
}

// out[t] = sum over k of w[t][k] * down(silu(gate x_t) * up x_t), every product in double.
void reference(const std::vector<Expert>& experts, int64_t H, int64_t FF, int T, int K, const double (&e4)[256],
               const std::vector<float>& x, const std::vector<int32_t>& ids, const std::vector<float>& wts,
               std::vector<double>& ref) {
    const size_t nsg = (size_t) (FF / 128) * (H / 128);
    ref.assign((size_t) T * H, 0.0);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const Expert& ex = experts[(size_t) ids[(size_t) t * K + k]];
            const uint8_t* cb = ex.blob.data();
            const float* sc = ex.scale.data();
            std::vector<double> hv((size_t) FF);
            for (int64_t f = 0; f < FF; ++f) {
                double g = 0.0, u = 0.0;
                for (int64_t c = 0; c < H; ++c) {
                    const size_t sidx = (size_t) (f / 128) * (H / 128) + (size_t) (c / 128);
                    const double xv = x[(size_t) t * H + c];
                    g += e4[cb[f * H + c]] * sc[sidx] * xv;
                    u += e4[cb[FF * H + f * H + c]] * sc[nsg + sidx] * xv;
                }
                hv[(size_t) f] = (g / (1.0 + std::exp(-g))) * u;
            }
            for (int64_t r = 0; r < H; ++r) {
                double y = 0.0;
                for (int64_t f = 0; f < FF; ++f) {
                    const size_t sidx = (size_t) (r / 128) * (FF / 128) + (size_t) (f / 128);
                    y += e4[cb[2 * FF * H + r * FF + f]] * sc[2 * nsg + sidx] * hv[(size_t) f];
                }
                ref[(size_t) t * H + r] += (double) wts[(size_t) t * K + k] * y;
            }
        }
}

}  // namespace

int main(int argc, char** argv) {
    struct Shape {
        int64_t H, FF;
        const char* name;
    };
    const Shape shapes[] = {
        {2048, 512, "35B experts (H 2048, FF 512)"},
        {2560, 640, "Flash-Next experts (H 2560, FF 640)"},
    };
    const int K = 8;
    double e4[256];
    e4m3_table(e4);
    std::mt19937 rng(20261205u);
    std::normal_distribution<float> gauss(0.f, 1.f);
    std::uniform_real_distribution<float> unit(0.5f, 1.5f);

    for (const Shape& sh : shapes) {
        const int64_t H = sh.H, FF = sh.FF;
        const bool real = argc > 1 && H == 2048;   // the checkpoint's experts are the 35B shape only
        std::vector<Expert> experts;
        if (real) {
            if (!load_blobs(argv[1], H, FF, 16, experts)) {
                std::fprintf(stderr, "cannot read %s\n", argv[1]);
                return 2;
            }
        } else {
            experts.resize(32);
            for (auto& ex : experts) random_expert(ex, H, FF, rng);
        }
        const int NE = (int) experts.size();
        std::printf("== %s: %d experts, %s\n", sh.name, NE, real ? "checkpoint bytes" : "random bytes");

        // device copies of the blobs, and the table of their addresses that the kernel reads
        std::vector<uint8_t*> dev_blob((size_t) NE, nullptr);
        for (int e = 0; e < NE; ++e) {
            const size_t nb = experts[(size_t) e].blob.size();
            CUDA_OK(cudaMalloc(&dev_blob[(size_t) e], nb));
            CUDA_OK(cudaMemcpy(dev_blob[(size_t) e], experts[(size_t) e].blob.data(), nb, cudaMemcpyHostToDevice));
        }
        uint8_t** d_table = nullptr;
        CUDA_OK(cudaMalloc(&d_table, (size_t) NE * sizeof(void*)));
        CUDA_OK(cudaMemcpy(d_table, dev_blob.data(), (size_t) NE * sizeof(void*), cudaMemcpyHostToDevice));

        for (int T : {1, 8}) {
            // activations, and routing: K distinct experts per token, weights that sum to one
            std::vector<float> x((size_t) T * H), wts((size_t) T * K);
            std::vector<int32_t> ids((size_t) T * K);
            for (auto& v : x) v = gauss(rng);
            for (int t = 0; t < T; ++t) {
                float sum = 0.f;
                for (int k = 0; k < K; ++k) {
                    int32_t e = 0;
                    bool fresh = false;
                    while (!fresh) {
                        e = (int32_t) (rng() % (unsigned) NE);
                        fresh = true;
                        for (int j = 0; j < k; ++j) fresh = fresh && ids[(size_t) t * K + j] != e;
                    }
                    ids[(size_t) t * K + k] = e;
                    wts[(size_t) t * K + k] = unit(rng);
                    sum += wts[(size_t) t * K + k];
                }
                for (int k = 0; k < K; ++k) wts[(size_t) t * K + k] /= sum;
            }
            std::vector<double> ref;
            reference(experts, H, FF, T, K, e4, x, ids, wts, ref);
            double ref_max = 0.0;
            for (double v : ref) ref_max = std::max(ref_max, std::fabs(v));

            // the GPU call
            float *d_x = nullptr, *d_wts = nullptr, *d_ws = nullptr, *d_out = nullptr;
            int32_t* d_ids = nullptr;
            CUDA_OK(cudaMalloc(&d_x, x.size() * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_wts, wts.size() * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)));
            CUDA_OK(cudaMalloc(&d_ws, moe_workspace_bytes(T, K, H, FF)));
            CUDA_OK(cudaMalloc(&d_out, (size_t) T * H * sizeof(float)));
            CUDA_OK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_wts, wts.data(), wts.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            MoeDecodeArgs a;
            a.H = H;
            a.FF = FF;
            a.T = T;
            a.K = K;
            a.x = d_x;
            a.ids = d_ids;
            a.wts = d_wts;
            a.blob = d_table;
            a.h = d_ws;
            a.y = d_ws + (size_t) T * K * FF;
            a.out = d_out;
            moe_decode_gpu(a);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<float> out((size_t) T * H);
            CUDA_OK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double err = 0.0;
            for (size_t i = 0; i < out.size(); ++i) err = std::max(err, std::fabs((double) out[i] - ref[i]));
            err /= ref_max;
            std::printf("T=%d: error relative to max|out| %.2e (max|out| %.3g)\n", T, err, ref_max);
            report(err < 1e-4, "routed experts match the fp64 reference");

            // timing: the whole window (three launches), as blob bytes read per second
            for (int i = 0; i < 5; ++i) moe_decode_gpu(a);
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            CUDA_OK(cudaEventCreate(&e0));
            CUDA_OK(cudaEventCreate(&e1));
            const int iters = 100;
            CUDA_OK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) moe_decode_gpu(a);
            CUDA_OK(cudaEventRecord(e1));
            CUDA_OK(cudaEventSynchronize(e1));
            float total_ms = 0.f;
            CUDA_OK(cudaEventElapsedTime(&total_ms, e0, e1));
            CUDA_OK(cudaEventDestroy(e0));
            CUDA_OK(cudaEventDestroy(e1));
            const double us = total_ms * 1000.0 / iters;
            const double bytes = (double) T * K * (double) moe_blob_bytes(H, FF);
            std::printf("T=%d: %.1f us per window, %d experts, %.1f GB/s of blob bytes\n", T, us, T * K,
                        bytes / (us * 1e-6) / 1e9);

            CUDA_OK(cudaFree(d_x));
            CUDA_OK(cudaFree(d_wts));
            CUDA_OK(cudaFree(d_ids));
            CUDA_OK(cudaFree(d_ws));
            CUDA_OK(cudaFree(d_out));
        }
        for (uint8_t* p : dev_blob) CUDA_OK(cudaFree(p));
        CUDA_OK(cudaFree(d_table));
    }
    std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "ALL PASS", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
