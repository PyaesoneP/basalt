// tests/exl3/exl3_parity.cu - the EXL3 device kernels (src/kernels/vendor/exl3/exl3.cu) against tools/exl3_ref.py's fixtures
// (python tools/exl3_ref.py fixtures tests/fixtures/exl3), integer and half K:
//   reconstruct_inner   the decoded W' bit for bit (the reference emulates the device's one FP16 FMA per weight)
//   mv                  y = x W for 3 activations at once and one at a time: ~1e-3 of the float64 reference (the
//                       rotated activations are FP16 in the kernel), and each column's bits independent of the others
//   reconstruct_rows    W as F16 rows, x W from it on the host against the reference
// It also prints an FNV hash of the integer-K outputs: compare it before and after a change to exl3.cu (DeepSeek's
// kernels must not move).
//
//   exl3_parity <fixture.bin>...      exit 0 pass, 1 fail, 77 no CUDA device
#include "basalt/kernels/vendor/exl3/exl3.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include <cuda_fp16.h>

namespace x3 = basalt::kernels::exl3k::exl3;

namespace {
struct Fix {
    int k = 0, n = 0, K = 0, ncol = 0;
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh, svh, wq;
    std::vector<float> x, y;
};
bool load(const char* path, Fix& f) {
    std::ifstream in(path, std::ios::binary);
    int32_t h[4];
    if (!in.read((char*) h, sizeof h)) return false;
    f.k = h[0], f.n = h[1], f.K = h[2], f.ncol = h[3];
    f.tr.resize(x3::trellis_bytes(f.k, f.n, f.K) / 4);
    f.suh.resize(f.k);
    f.svh.resize(f.n);
    f.x.resize((size_t) f.ncol * f.k);
    f.y.resize((size_t) f.ncol * f.n);
    f.wq.resize((size_t) f.k * f.n);
    in.read((char*) f.tr.data(), f.tr.size() * 4);
    in.read((char*) f.suh.data(), f.suh.size() * 2);
    in.read((char*) f.svh.data(), f.svh.size() * 2);
    in.read((char*) f.x.data(), f.x.size() * 4);
    in.read((char*) f.y.data(), f.y.size() * 4);
    in.read((char*) f.wq.data(), f.wq.size() * 2);
    return (bool) in;
}
double rel(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        num += (double) (a[i] - b[i]) * (a[i] - b[i]);
        den += (double) b[i] * b[i];
    }
    return std::sqrt(num / (den > 0 ? den : 1));
}
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const unsigned char* c = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ c[i]) * 1099511628211ull;
    return h;
}
template <class T>
T* up(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("exl3_parity: no CUDA device\n");
        return 77;
    }
    cudaStream_t s;
    cudaStreamCreate(&s);
    if (!x3::prepare(s)) {
        std::printf("exl3_parity: prepare failed\n");
        return 1;
    }
    int fails = 0;
    for (int a = 1; a < argc; ++a) {
        Fix f;
        if (!load(argv[a], f)) {
            std::printf("FAIL %s: cannot read\n", argv[a]);
            ++fails;
            continue;
        }
        uint32_t* dtr = up(f.tr);
        uint16_t* dsuh = up(f.suh);
        uint16_t* dsvh = up(f.svh);
        float* dx = up(f.x);
        x3::Mat m;
        m.trellis = dtr, m.suh = dsuh, m.svh = dsvh, m.k = f.k, m.n = f.n, m.K = f.K, m.cb = 2;
        const size_t kn = (size_t) f.k * f.n;
        bool ok = x3::supported(m);
        // the decoded W'
        uint16_t* dw = nullptr;
        cudaMalloc(&dw, kn * 2);
        x3::reconstruct_inner(m, dw, s);
        std::vector<uint16_t> w(kn);
        cudaMemcpyAsync(w.data(), dw, kn * 2, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        size_t wdiff = 0;
        for (size_t i = 0; i < kn; ++i) wdiff += w[i] != f.wq[i];
        ok &= wdiff == 0;
        // mv: all columns at once, then one at a time (the bits must agree)
        float* dy = nullptr;
        cudaMalloc(&dy, (size_t) f.ncol * f.n * 4);
        x3::MvJob j;
        j.m = &m, j.xf = dx, j.y = dy, j.ncol = f.ncol, j.xf_cs = (size_t) f.k, j.y_cs = (size_t) f.n;
        ok &= x3::mv(&j, 1, s);
        std::vector<float> y((size_t) f.ncol * f.n), y1((size_t) f.ncol * f.n);
        cudaMemcpyAsync(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost, s);
        for (int c = 0; c < f.ncol; ++c) {
            x3::MvJob jc = j;
            jc.ncol = 1, jc.xf = dx + (size_t) c * f.k, jc.y = dy + (size_t) c * f.n;
            ok &= x3::mv(&jc, 1, s);
        }
        cudaMemcpyAsync(y1.data(), dy, y1.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        const double emv = rel(y.data(), f.y.data(), y.size());
        const bool same_bits = std::memcmp(y.data(), y1.data(), y.size() * 4) == 0;
        ok &= emv < 3e-3 && same_bits;
        // the full W as F16 rows [n][k]
        x3::reconstruct_rows(m, dw, false, s);
        cudaMemcpyAsync(w.data(), dw, kn * 2, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        std::vector<float> yr((size_t) f.ncol * f.n);
        for (int c = 0; c < f.ncol; ++c)
            for (int r = 0; r < f.n; ++r) {
                double acc = 0;
                for (int i = 0; i < f.k; ++i)
                    acc += (double) f.x[(size_t) c * f.k + i] * __half2float(__ushort_as_half(w[(size_t) r * f.k + i]));
                yr[(size_t) c * f.n + r] = (float) acc;
            }
        const double erows = rel(yr.data(), f.y.data(), yr.size());
        ok &= erows < 3e-3;
        const cudaError_t e = cudaGetLastError();
        ok &= e == cudaSuccess && x3::launch_errors() == 0;
        fails += !ok;
        std::printf("%s %s: K code %2d  W' %zu/%zu differ  mv %.2e (columns %s)  rows %.2e  hash %016llx%s\n",
                    ok ? "ok  " : "FAIL", argv[a], f.K, wdiff, kn, emv, same_bits ? "same bits" : "DIFFER", erows,
                    (unsigned long long) fnv(y.data(), y.size() * 4, fnv(w.data(), kn * 2)),
                    e == cudaSuccess ? "" : cudaGetErrorString(e));
        cudaFree(dtr), cudaFree(dsuh), cudaFree(dsvh), cudaFree(dx), cudaFree(dw), cudaFree(dy);
    }
    return fails ? 1 : 0;
}
