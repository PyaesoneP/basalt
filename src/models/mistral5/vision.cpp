// src/models/mistral5/vision.cpp - see vision.hpp.
#include "models/mistral5/vision.hpp"

#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>

namespace basalt::models::mistral5 {

namespace {

constexpr float kEps = 1e-5f;                      // the tower's RMS norms
constexpr int kChunk = 512;                        // rows of a chunked product (the MLP's, the q|k|v one)
constexpr int kQueries = 64;                       // queries of an attention step (all heads at once)
// the release's processor: CLIP's mean and deviation
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

size_t up256(size_t b) { return (b + 255) / 256 * 256; }

struct Piece {   // a tensor's bytes in the file and its place in a staging image
    uint64_t off = 0, bytes = 0, at = 0;
};

}  // namespace

struct VisionEncoder::Impl {
    const Mistral5Model& m;
    int W = 0, F = 0, heads = 0, hd = 0, layers = 0, patch = 0, merge = 0, E = 0;
    float theta = 10000.f;
    int fd = -1;
    // a layer's tensors: attn_norm, ffn_norm (fp32), qkv, out, gate_up, down (BF16), at their offsets in a layer image
    std::vector<std::vector<Piece>> layer;
    size_t layer_bytes = 0;
    // the rest: patch, ln_pre, pre_proj_norm, merger, adapter_in, adapter_out
    std::vector<Piece> glob;
    size_t glob_bytes = 0;
    uint8_t* host[2] = {};        // pinned layer images
    uint8_t* host_glob = nullptr;
    cublasHandle_t blas = nullptr;
    cudaStream_t copy = nullptr;
    cudaEvent_t copied[2] = {}, computed[2] = {};

    explicit Impl(const Mistral5Model& mm) : m(mm) {}
    ~Impl() {
        if (copy) cudaStreamSynchronize(copy);
        for (cudaEvent_t e : {copied[0], copied[1], computed[0], computed[1]})
            if (e) cudaEventDestroy(e);
        if (copy) cudaStreamDestroy(copy);
        if (blas) cublasDestroy(blas);
        for (uint8_t* h : {host[0], host[1], host_glob})
            if (h) cudaFreeHost(h);
        if (fd >= 0) platform::close_fd(fd);
    }

    bool piece(const std::string& name, uint64_t want, int type, size_t& at, std::vector<Piece>& out, std::string& err) {
        const TensorRef* t = m.pack().find(name);
        if (!t || t->bytes != want || t->type != type) {
            err = "the pack's " + name + (t ? " has another shape or type" : " is missing");
            return false;
        }
        out.push_back({t->offset, t->bytes, at});
        at += up256(t->bytes);
        return true;
    }

    bool read(const std::vector<Piece>& ps, uint8_t* dst) const {
        for (const Piece& p : ps)
            if (!platform::pread_all(fd, dst + p.at, p.bytes, p.off)) return false;
        return true;
    }

    // C [M][N] (ldc) = alpha A [M][K] (BF16, lda) . B [N][K]^T (BF16) + beta C; C fp32 or BF16
    void gemm(const uint16_t* A, int64_t lda, const uint16_t* B, int64_t N, int64_t K, int64_t M, void* C, int64_t ldc,
              bool c_bf16, float beta, cudaStream_t st, float alpha = 1.f) {
        cublasSetStream(blas, st);
        const cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) M, (int) K, &alpha, B,
                                              CUDA_R_16BF, (int) K, A, CUDA_R_16BF, (int) lda, &beta, C,
                                              c_bf16 ? CUDA_R_16BF : CUDA_R_32F, (int) ldc, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("vision product failed (cuBLAS " + std::to_string((int) s) + ")");
    }
};

VisionEncoder::VisionEncoder(const Mistral5Model& m) : impl_(std::make_unique<Impl>(m)) {}
VisionEncoder::~VisionEncoder() = default;

bool VisionEncoder::init(std::string& err) {
    Impl& p = *impl_;
    const Geometry& g = p.m.geo();
    if (!g.vision) {
        err = "the pack holds no vision tower";
        return false;
    }
    p.W = g.v_width, p.F = g.v_ff, p.heads = g.v_heads, p.hd = g.v_width / g.v_heads, p.layers = g.v_layers;
    p.patch = g.v_patch, p.merge = g.v_merge, p.E = g.n_embd, p.theta = g.v_theta;
    if (p.hd != 128 || p.merge != 2) {
        err = "a vision tower this encoder does not run";
        return false;
    }
    const uint64_t W = p.W, F = p.F, E = p.E, pp = 3ull * p.patch * p.patch;
    constexpr int kF32 = 0, kBF16 = 30;
    p.layer.resize((size_t) p.layers);
    for (int l = 0; l < p.layers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        size_t at = 0;
        if (!p.piece(b + "attn_norm", W * 4, kF32, at, p.layer[(size_t) l], err) ||
            !p.piece(b + "ffn_norm", W * 4, kF32, at, p.layer[(size_t) l], err) ||
            !p.piece(b + "attn_qkv", 3 * W * W * 2, kBF16, at, p.layer[(size_t) l], err) ||
            !p.piece(b + "attn_out", W * W * 2, kBF16, at, p.layer[(size_t) l], err) ||
            !p.piece(b + "ffn_gate_up", 2 * F * W * 2, kBF16, at, p.layer[(size_t) l], err) ||
            !p.piece(b + "ffn_down", W * F * 2, kBF16, at, p.layer[(size_t) l], err))
            return false;
        p.layer_bytes = std::max(p.layer_bytes, at);
    }
    size_t at = 0;
    if (!p.piece("v.patch_embd", W * pp * 2, kBF16, at, p.glob, err) || !p.piece("v.ln_pre", W * 4, kF32, at, p.glob, err) ||
        !p.piece("v.pre_proj_norm", W * 4, kF32, at, p.glob, err) ||
        !p.piece("v.merger", W * W * 4 * 2, kBF16, at, p.glob, err) ||
        !p.piece("v.adapter_in", E * W * 2, kBF16, at, p.glob, err) ||
        !p.piece("v.adapter_out", E * E * 2, kBF16, at, p.glob, err))
        return false;
    p.glob_bytes = at;
    p.fd = platform::open_fd_utf8(p.m.pack().file.path());
    if (p.fd < 0) {
        err = "cannot open " + p.m.pack().file.path() + " for the vision tower's reads";
        return false;
    }
    for (uint8_t** h : {&p.host[0], &p.host[1]})
        if (cudaHostAlloc((void**) h, p.layer_bytes, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot pin the vision tower's layer buffers";
            return false;
        }
    if (cudaHostAlloc((void**) &p.host_glob, p.glob_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cublasCreate(&p.blas) != CUBLAS_STATUS_SUCCESS ||
        cudaStreamCreateWithFlags(&p.copy, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot set up the vision tower";
        return false;
    }
    for (cudaEvent_t* e : {&p.copied[0], &p.copied[1], &p.computed[0], &p.computed[1]})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the vision tower's events";
            return false;
        }
    if (!p.read(p.glob, p.host_glob)) {   // the merger's and the adapter's 68 MB stay pinned
        err = "cannot read the vision tower's projection weights";
        return false;
    }
    basalt::log::info("basalt mistral5", "vision tower: %d layers of width %d, %.2f GB of BF16 read from the pack per "
                      "picture through %.0f MiB of pinned buffers", p.layers, p.W,
                      (double) p.layers * (double) p.layer_bytes / 1e9, 2.0 * (double) p.layer_bytes / 1048576.0);
    return true;
}

void VisionEncoder::grid(int w, int h, int& gx, int& gy) const {
    const Impl& p = *impl_;
    const double cap = (double) p.m.geo().v_image;
    const double ratio = std::max((double) h / cap, (double) w / cap);
    double fw = w, fh = h;
    if (ratio > 1) {   // Python's round: halves to even
        fw = std::nearbyint((double) w / ratio);
        fh = std::nearbyint((double) h / ratio);
    }
    const int step = p.patch * p.merge;
    const int tw = ((int) fw - 1) / step + 1, th = ((int) fh - 1) / step + 1;
    gx = tw * p.merge;
    gy = th * p.merge;
}

size_t VisionEncoder::arena_bytes(int gx, int gy) const {
    const Impl& p = *impl_;
    const size_t N = (size_t) gx * gy, W = p.W, F = p.F, E = p.E, M = N / 4;
    const size_t start = up256(N * 3 * p.patch * p.patch * 4) * 2 + up256(N * 3 * p.patch * p.patch * 2);
    const size_t attn = up256((size_t) p.heads * kQueries * N * 4) + up256((size_t) p.heads * kQueries * N * 2);
    const size_t tail = up256(M * E * 4) * 2 + up256(M * E * 2);
    return 2 * up256(p.layer_bytes) + up256(p.glob_bytes) + up256(N * W * 4) + up256(N * W * 2) * 4 +
           up256((size_t) kChunk * (2 * F * 4 + F * 2 + 3 * W * 4)) + std::max({start, attn, tail}) + 4096;
}

bool VisionEncoder::encode(const vision::Image& img, uint8_t* arena, size_t bytes, cudaStream_t st, Picture& out,
                           std::string& err) {
    Impl& p = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    int gx = 0, gy = 0;
    grid(img.w, img.h, gx, gy);
    const int N = gx * gy, M = N / 4, W = p.W, F = p.F, E = p.E, PP = 3 * p.patch * p.patch;
    if (arena_bytes(gx, gy) > bytes) {
        err = "the picture's encode needs " + std::to_string(arena_bytes(gx, gy) >> 20) + " MiB of the card, lent " +
              std::to_string(bytes >> 20);
        return false;
    }
    // the release's processor: bicubic onto the grid, CLIP's normalisation, planar
    const vision::Image canvas = vision::resize_bicubic_to(img, gx * p.patch, gy * p.patch);
    const size_t px = (size_t) canvas.w * canvas.h;
    std::vector<float> planar(3 * px);
    for (size_t i = 0; i < px; ++i)
        for (int c = 0; c < 3; ++c) planar[(size_t) c * px + i] = ((float) canvas.rgb[i * 3 + c] / 255.0f - kMean[c]) / kStd[c];

    // the region
    uint8_t* at = arena;
    const auto take = [&](size_t b) {
        uint8_t* r = at;
        at += up256(b);
        return r;
    };
    uint8_t* wdev[2] = {take(p.layer_bytes), take(p.layer_bytes)};
    uint8_t* gdev = take(p.glob_bytes);
    float* x = (float*) take((size_t) N * W * 4);
    uint16_t* xn = (uint16_t*) take((size_t) N * W * 2);
    uint16_t* q = (uint16_t*) take((size_t) N * W * 2);
    uint16_t* k = (uint16_t*) take((size_t) N * W * 2);
    uint16_t* v = (uint16_t*) take((size_t) N * W * 2);
    float* cf = (float*) take((size_t) kChunk * (2 * F * 4 + F * 2 + 3 * W * 4));   // a chunk's products
    uint16_t* ch = (uint16_t*) ((uint8_t*) cf + (size_t) kChunk * 2 * F * 4);
    uint8_t* shared = at;   // the start's patches, the attention's scores, the tail's rows: one after another in time
    // the tail
    const uint16_t* gw[6];
    for (int i = 0; i < 6; ++i) gw[i] = (const uint16_t*) (gdev + p.glob[(size_t) i].at);
    try {
        if (cudaMemcpyAsync(gdev, p.host_glob, p.glob_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("the projection weights' copy failed");
        // patches: rows [N][3 * 14 * 14] in the conv weight's (channel, row, column) order, BF16 like the release's input
        float* d_planar = (float*) shared;
        float* d_patch = (float*) (shared + up256((size_t) N * PP * 4));
        uint16_t* d_pb = (uint16_t*) (shared + 2 * up256((size_t) N * PP * 4));
        if (cudaMemcpyAsync(d_planar, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("the picture's copy failed");
        v_patches(d_planar, gx, gy, p.patch, d_patch, st);
        round_bf16_pack(d_patch, d_pb, (int64_t) N * PP, st);
        p.gemm(d_pb, PP, gw[0], W, PP, N, x, W, false, 0.f, st);
        v_rms_bf16(x, (const float*) gw[1], N, W, kEps, xn, st);   // ln_pre: the stream starts as its BF16 output
        v_bf16_to_f32(xn, (int64_t) N * W, x, st);

        // the layers, each read into a pinned buffer while the one before computes
        const auto load = [&](int l) { return p.read(p.layer[(size_t) l], p.host[l & 1]); };
        std::future<bool> next = std::async(std::launch::async, load, 0);
        const float scale = 1.f / std::sqrt((float) p.hd);
        for (int l = 0; l < p.layers; ++l) {
            const int b = l & 1;
            if (!next.get()) throw std::runtime_error("reading the vision tower's layer " + std::to_string(l) + " failed");
            cudaStreamWaitEvent(p.copy, p.computed[b], 0);   // layer l - 2 is through this buffer on the card
            if (cudaMemcpyAsync(wdev[b], p.host[b], p.layer_bytes, cudaMemcpyHostToDevice, p.copy) != cudaSuccess)
                throw std::runtime_error("a vision layer's copy failed");
            cudaEventRecord(p.copied[b], p.copy);
            if (l + 1 < p.layers)
                next = std::async(std::launch::async, [&, l] {   // its pinned buffer is free once layer l - 1's copy is
                    cudaEventSynchronize(p.copied[(l + 1) & 1]);
                    return load(l + 1);
                });
            cudaStreamWaitEvent(st, p.copied[b], 0);
            const std::vector<Piece>& pc = p.layer[(size_t) l];
            const float* an = (const float*) (wdev[b] + pc[0].at);
            const float* fn = (const float*) (wdev[b] + pc[1].at);
            const uint16_t* wqkv = (const uint16_t*) (wdev[b] + pc[2].at);
            const uint16_t* wo = (const uint16_t*) (wdev[b] + pc[3].at);
            const uint16_t* wgu = (const uint16_t*) (wdev[b] + pc[4].at);
            const uint16_t* wd = (const uint16_t*) (wdev[b] + pc[5].at);
            // attention
            v_rms_bf16(x, an, N, W, kEps, xn, st);
            for (int r0 = 0; r0 < N; r0 += kChunk) {
                const int R = std::min(kChunk, N - r0);
                p.gemm(xn + (size_t) r0 * W, W, wqkv, 3 * W, W, R, cf, 3 * W, false, 0.f, st);
                v_qkv_rope(cf, R, r0, gx, p.heads, p.hd, p.theta, q + (size_t) r0 * W, k + (size_t) r0 * W,
                           v + (size_t) r0 * W, st);
            }
            float* S = (float*) shared;
            uint16_t* P = (uint16_t*) (shared + up256((size_t) p.heads * kQueries * N * 4));
            cublasSetStream(p.blas, st);
            for (int q0 = 0; q0 < N; q0 += kQueries) {
                const int Qc = std::min(kQueries, N - q0);
                const float zero = 0.f, one = 1.f;
                // per head: S^T [N][Qc] (column-major) = K_h . Q_h^T, scaled
                cublasStatus_t s = cublasGemmStridedBatchedEx(
                    p.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, Qc, p.hd, &scale, k, CUDA_R_16BF, W, p.hd,
                    q + (size_t) q0 * W, CUDA_R_16BF, W, p.hd, &zero, S, CUDA_R_32F, N, (long long) N * Qc, p.heads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("vision attention scores failed");
                v_softmax_bf16(S, (int64_t) p.heads * Qc, N, P, st);
                // per head: O_h^T [hd][Qc] = V_h^T . P_h^T, into the rows' head columns (xn: its input is used up)
                s = cublasGemmStridedBatchedEx(p.blas, CUBLAS_OP_N, CUBLAS_OP_N, p.hd, Qc, N, &one, v, CUDA_R_16BF, W,
                                               p.hd, P, CUDA_R_16BF, N, (long long) N * Qc, &zero, xn + (size_t) q0 * W,
                                               CUDA_R_16BF, W, p.hd, p.heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("vision attention values failed");
            }
            p.gemm(xn, W, wo, W, W, N, x, W, false, 1.f, st);   // x += attention . wo^T
            // the gated MLP
            v_rms_bf16(x, fn, N, W, kEps, xn, st);
            for (int r0 = 0; r0 < N; r0 += kChunk) {
                const int R = std::min(kChunk, N - r0);
                p.gemm(xn + (size_t) r0 * W, W, wgu, 2 * F, W, R, cf, 2 * F, false, 0.f, st);
                v_swiglu(cf, R, F, ch, st);
                p.gemm(ch, F, wd, W, F, R, x + (size_t) r0 * W, W, false, 1.f, st);
            }
            cudaEventRecord(p.computed[b], st);
        }
        // the final norm, the 2x2 merge, the adapter
        v_rms_bf16(x, (const float*) gw[2], N, W, kEps, xn, st);
        v_unfold2(xn, gx, gy, W, q, st);                            // [M][4 W] in the q rows' room (N W >= M 4 W)
        float* mf = (float*) shared;
        uint16_t* mb = (uint16_t*) (shared + up256((size_t) M * E * 4));
        float* of = (float*) (shared + up256((size_t) M * E * 4) + up256((size_t) M * E * 2));
        p.gemm(q, 4 * W, gw[3], W, 4 * W, M, mf, W, false, 0.f, st);
        round_bf16_pack(mf, mb, (int64_t) M * W, st);
        p.gemm(mb, W, gw[4], E, W, M, mf, E, false, 0.f, st);
        v_gelu_bf16(mf, (int64_t) M * E, mb, st);
        p.gemm(mb, E, gw[5], E, E, M, of, E, false, 0.f, st);
        out.mx = gx / 2;
        out.my = gy / 2;
        out.rows.resize((size_t) M * E);
        if (cudaMemcpyAsync(out.rows.data(), of, out.rows.size() * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            throw std::runtime_error(std::string("the encode failed: ") + cudaGetErrorString(cudaGetLastError()));
    } catch (const std::exception& e) {
        cudaStreamSynchronize(st);
        cudaStreamSynchronize(p.copy);
        err = e.what();
        return false;
    }
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool decode_picture(const std::vector<uint8_t>& bytes, vision::Image& out, std::string& err) {
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(bytes.data(), bytes.size(), out, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty())   // laid over white, as the release's processor pastes an RGBA picture
        for (size_t i = 0; i < alpha.size(); ++i)
            for (int c = 0; c < 3; ++c) {
                const int a = alpha[i], s = out.rgb[i * 3 + c];
                out.rgb[i * 3 + c] = (uint8_t) ((s * a + 255 * (255 - a) + 127) / 255);
            }
    return true;
}

}  // namespace basalt::models::mistral5
