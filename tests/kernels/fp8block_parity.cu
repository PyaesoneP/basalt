// tests/kernels/fp8block_parity.cu - the FP8 block-scaled kernels against a double-precision reference: the code table,
// the CPU and GPU matvec at the 35B and Flash-Next expert shapes, and the fp16 dequantizer.
#include "basalt/kernels/fp8block.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using basalt::kernels::fp8b::dequant_f16_gpu;
using basalt::kernels::fp8b::e4m3_value;
using basalt::kernels::fp8b::matvec_cpu;
using basalt::kernels::fp8b::matvec_gpu;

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

// E4M3 from its definition, in double.
double e4m3_ref(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    const double v = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (b & 0x80) ? -v : v;
}

// fp16 bits to float, on the host.
float half_to_float(uint16_t h) {
    const int s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0f + m / 1024.0f, e - 15);
    return s ? -v : v;
}

}  // namespace

int main() {
    // every valid code decodes to its definition
    double worst = 0.0;
    for (int b = 0; b < 256; ++b) {
        if ((b & 0x7F) == 0x7F) continue;
        worst = std::max(worst, std::fabs((double) e4m3_value((uint8_t) b) - e4m3_ref((uint8_t) b)));
    }
    std::printf("e4m3_value: max |diff| over the 254 valid codes %.3g\n", worst);
    report(worst == 0.0, "e4m3_value matches the definition");

    struct Shape {
        int64_t rows, cols;
        const char* name;
    };
    const Shape shapes[] = {
        {512, 2048, "35B gate/up     512 x 2048"},
        {2048, 512, "35B down       2048 x 512"},
        {640, 2560, "Flash-Next gate/up  640 x 2560"},
        {2560, 640, "Flash-Next down     2560 x 640"},
    };
    std::mt19937 rng(20261204u);
    std::uniform_int_distribution<int> any_byte(0, 255);
    std::uniform_real_distribution<float> unit(0.5f, 1.5f);
    std::normal_distribution<float> gauss(0.f, 1.f);

    for (const Shape& sh : shapes) {
        const int64_t rows = sh.rows, cols = sh.cols;
        const size_t n = (size_t) (rows * cols), nsc = (size_t) ((rows / 128) * (cols / 128));
        std::vector<uint8_t> codes(n);
        for (auto& c : codes) {
            int b = any_byte(rng);
            if ((b & 0x7F) == 0x7F) b = 0x7E;   // NaN codes do not occur in a checkpoint
            c = (uint8_t) b;
        }
        std::vector<float> scales(nsc);
        for (auto& s : scales) s = 0.01f * unit(rng);

        uint8_t* d_codes = nullptr;
        float* d_scales = nullptr;
        CUDA_OK(cudaMalloc(&d_codes, n));
        CUDA_OK(cudaMalloc(&d_scales, nsc * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_codes, codes.data(), n, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_scales, scales.data(), nsc * sizeof(float), cudaMemcpyHostToDevice));

        for (int nt : {1, 8}) {
            std::vector<float> x((size_t) nt * cols);
            for (auto& v : x) v = gauss(rng);

            // reference: fp64 dequant times fp64 activations
            std::vector<double> ref((size_t) nt * rows, 0.0);
            for (int t = 0; t < nt; ++t)
                for (int64_t r = 0; r < rows; ++r) {
                    double acc = 0.0;
                    for (int64_t cb = 0; cb < cols / 128; ++cb) {
                        double blk = 0.0;
                        for (int64_t k = 0; k < 128; ++k) {
                            const size_t c = (size_t) (cb * 128 + k);
                            blk += e4m3_ref(codes[(size_t) (r * cols) + c]) * (double) x[(size_t) (t * cols) + c];
                        }
                        acc += (double) scales[(size_t) ((r / 128) * (cols / 128) + cb)] * blk;
                    }
                    ref[(size_t) (t * rows + r)] = acc;
                }
            double ref_max = 0.0;
            for (double v : ref) ref_max = std::max(ref_max, std::fabs(v));

            std::vector<float> y_cpu((size_t) nt * rows, 0.f), y_gpu((size_t) nt * rows, 0.f);
            const auto c0 = std::chrono::steady_clock::now();
            matvec_cpu(codes.data(), scales.data(), rows, cols, x.data(), nt, y_cpu.data(), 0, rows);
            const auto c1 = std::chrono::steady_clock::now();
            const double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

            float* d_x = nullptr;
            float* d_y = nullptr;
            CUDA_OK(cudaMalloc(&d_x, x.size() * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_y, y_gpu.size() * sizeof(float)));
            CUDA_OK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
            matvec_gpu(d_codes, d_scales, rows, cols, d_x, nt, d_y, nullptr);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

            cudaEvent_t e0 = nullptr, e1 = nullptr;
            CUDA_OK(cudaEventCreate(&e0));
            CUDA_OK(cudaEventCreate(&e1));
            for (int i = 0; i < 5; ++i) matvec_gpu(d_codes, d_scales, rows, cols, d_x, nt, d_y, nullptr);
            const int iters = 200;
            CUDA_OK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) matvec_gpu(d_codes, d_scales, rows, cols, d_x, nt, d_y, nullptr);
            CUDA_OK(cudaEventRecord(e1));
            CUDA_OK(cudaEventSynchronize(e1));
            float gpu_total_ms = 0.f;
            CUDA_OK(cudaEventElapsedTime(&gpu_total_ms, e0, e1));
            const double gpu_us = gpu_total_ms * 1000.0 / iters;
            CUDA_OK(cudaEventDestroy(e0));
            CUDA_OK(cudaEventDestroy(e1));

            double err_cpu = 0.0, err_gpu = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                err_cpu = std::max(err_cpu, std::fabs((double) y_cpu[i] - ref[i]));
                err_gpu = std::max(err_gpu, std::fabs((double) y_gpu[i] - ref[i]));
            }
            err_cpu /= ref_max;
            err_gpu /= ref_max;
            std::printf("%s nt=%d: cpu %.2f ms (1 thread), gpu %.1f us (%.0f GB/s of codes), error relative to max|y|: cpu %.2e gpu %.2e\n",
                        sh.name, nt, cpu_ms, gpu_us, (double) n / (gpu_us * 1e-6) / 1e9, err_cpu, err_gpu);
            report(err_cpu < 1e-4 && err_gpu < 1e-4, "matvec matches the fp64 reference");
            CUDA_OK(cudaFree(d_x));
            CUDA_OK(cudaFree(d_y));
        }

        // fp16 dequantizer: every weight within half-precision rounding of the fp64 weight
        uint16_t* d_out = nullptr;
        CUDA_OK(cudaMalloc(&d_out, n * sizeof(uint16_t)));
        dequant_f16_gpu(d_codes, d_scales, rows, cols, d_out, nullptr);
        CUDA_OK(cudaGetLastError());
        std::vector<uint16_t> h(n);
        CUDA_OK(cudaMemcpy(h.data(), d_out, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        bool deq_ok = true;
        double deq_worst = 0.0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < cols; ++c) {
                const size_t i = (size_t) (r * cols + c);
                const double w = e4m3_ref(codes[i]) * (double) scales[(size_t) ((r / 128) * (cols / 128) + c / 128)];
                const double got = half_to_float(h[i]);
                const double tol = std::fabs(w) / 2048.0 + 1e-7;   // 2^-11 relative; 2^-25 absolute below the normal range
                deq_ok = deq_ok && std::fabs(got - w) <= tol;
                deq_worst = std::max(deq_worst, std::fabs(got - w));
            }
        std::printf("%s dequant_f16: max |error| %.3g\n", sh.name, deq_worst);
        report(deq_ok, "fp16 dequant within half-precision rounding");
        CUDA_OK(cudaFree(d_out));
        CUDA_OK(cudaFree(d_codes));
        CUDA_OK(cudaFree(d_scales));
    }
    std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "ALL PASS", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
