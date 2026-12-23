// src/vision/encoder_cuda.cu - see basalt/vision/encoder_cuda.hpp.
#include "basalt/core/on_device.hpp"
#include "basalt/vision/encoder_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "basalt/vision/preprocess.hpp"
#include "vision_kernels.cuh"

namespace basalt::vision {

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) { fail(std::string(#x) + ": " + cudaGetErrorString(e_)); return false; } \
    } while (0)
#define CB(x)                                                                                    \
    do {                                                                                         \
        cublasStatus_t s_ = (x);                                                                 \
        if (s_ != CUBLAS_STATUS_SUCCESS) { fail(std::string(#x) + " failed: " + std::to_string((int) s_)); return false; } \
    } while (0)

namespace {
__global__ void probe_kernel(int*) {}
}  // namespace

bool probe_device(std::string& err) {
    probe_kernel<<<1, 1>>>(nullptr);
    const cudaError_t launched = cudaGetLastError();     // a cubin this card lacks is reported by the launch
    const cudaError_t e = launched == cudaSuccess ? cudaDeviceSynchronize() : launched;
    if (e != cudaSuccess) {
        err = cudaGetErrorString(e);
        (void) cudaGetLastError();                       // leave the error state clean for whatever tries next
        return false;
    }
    return true;
}

void* current_context() {
    // the runtime makes its context current on first use; the driver's own call through the runtime's entry
    // points, so nothing links the driver library
    if (cudaFree(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &fn, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuCtxGetCurrent", &fn, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || fn == nullptr || q != cudaDriverEntryPointSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    void* ctx = nullptr;
    return reinterpret_cast<int (*)(void**)>(fn)(&ctx) == 0 ? ctx : nullptr;
}

namespace {
constexpr int H = 16;   // heads

constexpr size_t kAlign = 256;
// the product library's scratch: a fixed size, so the algorithm choice never depends on where the arena sits
constexpr size_t kBlasWorkspace = 32u << 20;

size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

// A projector tensor's first `count` values as F32: an F32 tensor (ggml type 0) as it is, or a BF16 (type 30) or F16
// (type 1, an EXL3 pack's) one widened, which is exact.  The tensor holds `stored` values (count when negative).  False
// when the type or the element count differs.
bool f32_values(const TensorRef& t, int64_t count, float* dst, int64_t stored = -1) {
    if (t.elems() != (stored < 0 ? count : stored) || count > t.elems()) return false;
    if (t.type == 0) {
        std::memcpy(dst, t.data, (size_t) count * sizeof(float));
        return true;
    }
    const auto* src = (const uint16_t*) t.data;
    if (t.type == 1) {
        for (int64_t i = 0; i < count; ++i) dst[i] = __half2float(__ushort_as_half(src[i]));
        return true;
    }
    if (t.type != 30) return false;
    for (int64_t i = 0; i < count; ++i) {
        const uint32_t bits = (uint32_t) src[i] << 16;
        std::memcpy(dst + i, &bits, sizeof bits);
    }
    return true;
}

// Whether F16 values [from, to) of a tensor are all zero (either sign).
bool f16_zero(const TensorRef& t, int64_t from, int64_t to) {
    if (t.type != 1 || t.elems() < to) return false;
    const auto* v = (const uint16_t*) t.data;
    for (int64_t i = from; i < to; ++i)
        if ((v[i] & 0x7fffu) != 0) return false;
    return true;
}

}  // namespace

struct CudaEncoder::Impl {
    // byte offsets of the tensors inside the weight image (host copy and device region share the layout)
    struct LayerOff {
        size_t ln1w, ln1b, ln2w, ln2b, bqkv, bo, bup, bdown, wqkv, wo, wup, wdown;
    };
    struct Layer {
        float *ln1w, *ln1b, *ln2w, *ln2b, *bqkv, *bo, *bup, *bdown;
        void *wqkv, *wo, *wup, *wdown;   // 16-bit: BF16, or FP16 when f16
    };
    int layers = 0, proj = 0, nmax = 0;
    bool f16 = false;   // the projector's matrices are EXL3, reconstructed as FP16: the products run in FP16
    float eps = 1e-6f;
    // the tower's width, MLP width, head width and its padded row in q, k and v
    static constexpr int E = 1152, F = 4304, D = 72, DP = 80;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int device = -1;
    int image_device = -1;
    std::string err;
    // weight image
    uint8_t* image = nullptr;
    bool image_pinned = false;
    size_t wbytes = 0;
    size_t o_wpatch = 0, o_wpatch2 = 0, o_bpatch = 0, o_pos = 0, o_postw = 0, o_postb = 0, o_bm0 = 0, o_bm2 = 0, o_wm0 = 0, o_wm2 = 0;
    std::vector<LayerOff> LO;
    // placement
    uint8_t* arena = nullptr;
    size_t arena_size = 0;
    std::vector<Layer> L;
    float *wpatch = nullptr, *wpatch2 = nullptr, *bpatch = nullptr, *pos = nullptr, *postw = nullptr, *postb = nullptr, *bm0 = nullptr, *bm2 = nullptr;
    void *wm0 = nullptr, *wm2 = nullptr;
    // work buffers (nmax patches)
    float *d_patches = nullptr, *x = nullptr, *g = nullptr, *rope = nullptr, *d_out = nullptr;
    void* act = nullptr;   // the product inputs: BF16, or FP16 when f16
    __half *qh = nullptr, *kh = nullptr, *vh = nullptr;

    struct StreamSyncOnFail {
        cudaStream_t s;
        bool ok = false;
        ~StreamSyncOnFail() {
            if (!ok && s) {
                (void) cudaStreamSynchronize(s);
                (void) cudaGetLastError();
            }
        }
    };

    void fail(const std::string& s) { err = s; }
    ~Impl() {
        const basalt::core::OnDevice od(device);
        if (stream) (void) cudaStreamSynchronize(stream);
        if (own) {
            cudaFree(own);
            own = nullptr;
        }
        release_image();
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }
    void release_image() {
        if (!image) return;
        if (image_pinned) {
            const basalt::core::OnDevice od(image_device >= 0 ? image_device : device);
            cudaFreeHost(image);
        } else {
            std::free(image);
        }
        image = nullptr;
        image_pinned = false;
        image_device = -1;
    }

    // the work buffers' sizes for `patches` patches, in placement order
    struct Work {
        size_t patches, x, g, act, rope, q, k, v, out, blas;
        size_t total() const { return patches + x + g + act + rope + q + k + v + out + blas; }
    };
    Work work(size_t N) const {
        return {up(N * 768 * 4), up(N * E * 4), up(N * F * 4), up(N * F * 2), up(N * 36 * 2 * 4),
                up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2),
                up(N / 4 * (size_t) proj * 4), kBlasWorkspace};
    }

    // Y[M][N] = X[M][K] . W[N][K]^T
    // in the projector's 16-bit type (BF16, or FP16 when f16)
    bool gemm16(const void* X, const void* W, float* Y, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        const cudaDataType t = f16 ? CUDA_R_16F : CUDA_R_16BF;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, t, K, X, t, K, &zero, Y,
                        CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }
    bool gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_32F, K, X, CUDA_R_32F, K, &zero, Y,
                        CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }

    bool create(std::string& e) {
        if (stream && blas) return true;
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            e = "cannot query the encoder's CUDA device";
            return false;
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
            if (blas) { cublasDestroy(blas); blas = nullptr; }
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
            (void) cudaGetLastError();
            e = "cannot create the encoder's stream and product handle";
            return false;
        }
        device = dev;
        return true;
    }

    bool stage(const Mmproj& m, bool pinned, std::string& e, const Exl3Rebuild& rebuild) {
        const Hparams& h = m.hp();
        if (h.embd != E || h.heads != H || h.ffn != F || h.patch != 16 || h.merge != 2 || h.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        {
            const TensorRef* q0 = m.find("v.blk.0.attn_q.weight");
            f16 = q0 && is_exl3(q0->type);
            if (f16 && !rebuild) {
                e = "the projector's matrices are EXL3, and this program has no kernels to reconstruct them (the engine has)";
                return false;
            }
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch = take((size_t) E * 768 * 4);
        o_wpatch2 = take((size_t) E * 1536 * 4);
        o_bpatch = take((size_t) E * 4);
        o_pos = take((size_t) E * 2304 * 4);
        o_postw = take((size_t) E * 4);
        o_postb = take((size_t) E * 4);
        o_bm0 = take((size_t) 4 * E * 4);
        o_bm2 = take((size_t) proj * 4);
        o_wm0 = take((size_t) 4 * E * 4 * E * 2);
        o_wm2 = take((size_t) 4 * E * proj * 2);
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
            y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
            y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
            y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
        }
        wbytes = cur;
        release_image();
        if (pinned) {
            int img_dev = -1;
            if (cudaGetDevice(&img_dev) == cudaSuccess) image_device = img_dev;
            else { (void) cudaGetLastError(); image_device = -1; }
            if (cudaHostAlloc((void**) &image, wbytes, cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                image = nullptr;
                image_device = -1;
                e = "cannot pin the encoder weights";
                return false;
            }
            image_pinned = true;
        } else {
            image = (uint8_t*) std::malloc(wbytes);
            image_pinned = false;
            image_device = -1;
            if (!image) { e = "out of memory"; return false; }
        }
        std::memset(image, 0, wbytes);
        std::string er;
        bool ok = true;
        auto put = [&](size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
            const auto* t = m.need(n, type, count, er);
            if (!t) { ok = false; return; }
            std::memcpy(image + off, t->data, (size_t) count * esize);
        };
        // F32 tensors come as F32 or as the checkpoint's BF16 (a pack keeps that dtype): widened here, exactly
        auto f32 = [&](size_t off, const std::string& n, int64_t c) {
            const TensorRef* t = m.find(n);
            if (!t || !f32_values(*t, c, (float*) (image + off))) {
                er = "the projector has no F32 or BF16 tensor " + n + " of the right size";
                ok = false;
            }
        };
        auto b16 = [&](size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); };
        // an EXL3 matrix (ne [n_in, n_out]) reconstructed as FP16 rows: rows [0, rows) of its n_out, each its first
        // `cols` of n_in values
        std::vector<uint16_t> rows16;
        auto exl3 = [&](size_t off, const std::string& stem, int64_t n_in, int64_t n_out, int64_t rows, int64_t cols) {
            if (!ok) return;
            const TensorRef* t = m.find(stem + ".weight");
            const TensorRef* su = m.find(stem + ".exl3_suh");
            const TensorRef* sv = m.find(stem + ".exl3_svh");
            if (!t || !is_exl3(t->type) || t->ne.size() != 2 || t->ne[0] != n_in || t->ne[1] != n_out || !su ||
                su->type != 1 || su->elems() != n_in || !sv || sv->type != 1 || sv->elems() != n_out) {
                er = "the projector has no EXL3 matrix " + stem + " of " + std::to_string(n_in) + " x " +
                     std::to_string(n_out) + " with its F16 scales";
                ok = false;
                return;
            }
            rows16.resize((size_t) n_in * n_out);
            if (!rebuild(t->type, t->data, su->data, sv->data, (int) n_in, (int) n_out, rows16.data(), er)) {
                er = stem + ": " + er;
                ok = false;
                return;
            }
            auto* d = (uint16_t*) (image + off);
            for (int64_t r = 0; r < rows; ++r) std::memcpy(d + r * cols, rows16.data() + r * n_in, (size_t) cols * 2);
        };
        {
            // the two temporal taps are summed (an image is two equal frames); a video group's taps stay apart
            std::vector<float> tap0((size_t) E * 768), tap1((size_t) E * 768);
            const TensorRef* w0 = m.find("v.patch_embd.weight");
            const TensorRef* w1 = m.find("v.patch_embd.weight.1");
            if (w0 && w1 && f32_values(*w0, (int64_t) E * 768, tap0.data()) && f32_values(*w1, (int64_t) E * 768, tap1.data())) {
                float* w = (float*) (image + o_wpatch);
                for (size_t i = 0; i < (size_t) E * 768; ++i) w[i] = tap0[i] + tap1[i];
                float* w2 = (float*) (image + o_wpatch2);
                for (size_t e = 0; e < (size_t) E; ++e)
                    for (size_t c = 0; c < 3; ++c) {
                        std::memcpy(w2 + e * 1536 + c * 512, tap0.data() + e * 768 + c * 256, 256 * sizeof(float));
                        std::memcpy(w2 + e * 1536 + c * 512 + 256, tap1.data() + e * 768 + c * 256, 256 * sizeof(float));
                    }
            } else {
                er = "the projector's patch embedding taps are not F32 or BF16 of the right size";
                ok = false;
            }
        }
        f32(o_bpatch, "v.patch_embd.bias", E);
        f32(o_pos, "v.position_embd.weight", (int64_t) E * 2304);
        f32(o_postw, "v.post_ln.weight", E);
        f32(o_postb, "v.post_ln.bias", E);
        f32(o_bm0, "mm.0.bias", 4 * E);
        f32(o_bm2, "mm.2.bias", proj);
        if (f16) {
            exl3(o_wm0, "mm.0", 4 * E, 4 * E, 4 * E, 4 * E);
            exl3(o_wm2, "mm.2", 4 * E, proj, proj, 4 * E);
        } else {
            b16(o_wm0, "mm.0.weight", (int64_t) 4 * E * 4 * E);
            b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
        }
        for (int l = 0; ok && f16 && l < layers; ++l) {
            // an EXL3 projector: q, k and v apart (stacked here into the fused rows), the MLP width maybe padded past F.
            // The padding rows of ffn_up have svh and bias 0, so their outputs, their GELU and their part of ffn_down
            // are exactly 0: they are dropped, and checked to be so.
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[l];
            const TensorRef* up = m.find(p + "ffn_up.weight");
            const int64_t pf = up && up->ne.size() == 2 ? up->ne[1] : 0;
            const TensorRef* upv = m.find(p + "ffn_up.exl3_svh");
            const TensorRef* upb = m.find(p + "ffn_up.bias");
            if (pf < F || !upv || !upb || !f16_zero(*upv, F, pf) || !f16_zero(*upb, F, pf)) {
                er = p + "ffn_up: its width " + std::to_string(pf) + " is not F (" + std::to_string(F) +
                     ") or F padded with zero rows";
                ok = false;
                break;
            }
            f32(y.ln1w, p + "ln1.weight", E); f32(y.ln1b, p + "ln1.bias", E);
            f32(y.ln2w, p + "ln2.weight", E); f32(y.ln2b, p + "ln2.bias", E);
            f32(y.bo, p + "attn_out.bias", E);
            if (!f32_values(*upb, F, (float*) (image + y.bup), pf)) { er = p + "ffn_up.bias"; ok = false; }
            f32(y.bdown, p + "ffn_down.bias", E);
            const char* qkv[3] = {"attn_q", "attn_k", "attn_v"};
            for (int j = 0; j < 3; ++j) {
                f32(y.bqkv + (size_t) j * E * 4, p + qkv[j] + ".bias", E);
                exl3(y.wqkv + (size_t) j * E * E * 2, p + qkv[j], E, E, E, E);
            }
            exl3(y.wo, p + "attn_out", E, E, E, E);
            exl3(y.wup, p + "ffn_up", E, pf, F, E);
            exl3(y.wdown, p + "ffn_down", pf, E, E, F);
        }
        for (int l = 0; ok && !f16 && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[l];
            f32(y.ln1w, p + "ln1.weight", E); f32(y.ln1b, p + "ln1.bias", E);
            f32(y.ln2w, p + "ln2.weight", E); f32(y.ln2b, p + "ln2.bias", E);
            f32(y.bo, p + "attn_out.bias", E);
            f32(y.bup, p + "ffn_up.bias", F); f32(y.bdown, p + "ffn_down.bias", E);
            f32(y.bqkv, p + "attn_qkv.bias", 3 * E);
            b16(y.wqkv, p + "attn_qkv.weight", (int64_t) 3 * E * E);
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
            b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        }
        if (!ok) { e = er; release_image(); return false; }
        return true;
    }

    size_t arena_bytes(int max_tokens) const {
        return max_tokens > 0 && max_tokens <= INT_MAX / 4 ? wbytes + work((size_t) max_tokens * 4).total() : 0;
    }

    bool attach(void* base, size_t bytes, int max_tokens, std::string& e) {
        if (!image) { e = "the encoder weights are not staged"; return false; }
        if (max_tokens <= 0 || max_tokens > INT_MAX / 4) { e = "invalid max_tokens"; return false; }
        if (!create(e)) return false;
        const int new_nmax = max_tokens * 4;
        const Work w = work((size_t) new_nmax);
        if (bytes < wbytes + w.total()) { e = "the encoder's device region is too small"; return false; }
        const basalt::core::OnDevice od(device);
        struct AttachGuard {
            Impl* self;
            bool ok = false;
            ~AttachGuard() {
                if (!ok) {
                    if (self->stream) {
                        (void) cudaStreamSynchronize(self->stream);
                        (void) cudaGetLastError();
                    }
                    self->arena = nullptr;
                    self->arena_size = 0;
                    self->nmax = 0;
                }
            }
        } guard{this};
        arena = (uint8_t*) base;
        arena_size = bytes;
        nmax = new_nmax;
        auto at = [&](size_t off) { return arena + off; };
        wpatch = (float*) at(o_wpatch); wpatch2 = (float*) at(o_wpatch2); bpatch = (float*) at(o_bpatch); pos = (float*) at(o_pos);
        postw = (float*) at(o_postw); postb = (float*) at(o_postb); bm0 = (float*) at(o_bm0); bm2 = (float*) at(o_bm2);
        wm0 = at(o_wm0); wm2 = at(o_wm2);
        L.resize(layers);
        for (int l = 0; l < layers; ++l) {
            const LayerOff& o = LO[l];
            Layer& y = L[l];
            y.ln1w = (float*) at(o.ln1w); y.ln1b = (float*) at(o.ln1b); y.ln2w = (float*) at(o.ln2w); y.ln2b = (float*) at(o.ln2b);
            y.bqkv = (float*) at(o.bqkv); y.bo = (float*) at(o.bo); y.bup = (float*) at(o.bup); y.bdown = (float*) at(o.bdown);
            y.wqkv = at(o.wqkv); y.wo = at(o.wo);
            y.wup = at(o.wup); y.wdown = at(o.wdown);
        }
        size_t cur = wbytes;
        auto next = [&](size_t n) { uint8_t* p = at(cur); cur += n; return p; };
        d_patches = (float*) next(w.patches); x = (float*) next(w.x); g = (float*) next(w.g);
        act = next(w.act); rope = (float*) next(w.rope);
        qh = (__half*) next(w.q); kh = (__half*) next(w.k); vh = (__half*) next(w.v);
        d_out = (float*) next(w.out);
        uint8_t* ws = next(w.blas);
        CB(cublasSetWorkspace(blas, ws, w.blas));
        CK(cudaMemcpyAsync(arena, image, wbytes, cudaMemcpyHostToDevice, stream));
        // the padding columns of q, k, v stay zero for good: the kernels write columns 0..71 only
        {
            CK(cudaMemsetAsync(qh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(kh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(vh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
        }
        CK(cudaStreamSynchronize(stream));
        guard.ok = true;
        return true;
    }

    void detach() {
        const basalt::core::OnDevice od(device);
        if (stream) cudaStreamSynchronize(stream);
        arena = nullptr;
        arena_size = 0;
        nmax = 0;
    }

    bool init(const Mmproj& m, int max_tokens, std::string& e, const Exl3Rebuild& rebuild) {
        if (max_tokens <= 0 || max_tokens > INT_MAX / 4) { e = "invalid max_tokens"; return false; }
        if (own) {
            const basalt::core::OnDevice od(device);
            detach();
            cudaFree(own);
            own = nullptr;
        }
        if (!stage(m, false, e, rebuild)) return false;
        if (!create(e)) { release_image(); return false; }
        const basalt::core::OnDevice od(device);
        void* base = nullptr;
        const size_t bytes = arena_bytes(max_tokens);
        if (cudaMalloc(&base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            release_image();
            e = "out of device memory";
            return false;
        }
        if (!attach(base, bytes, max_tokens, e)) {
            cudaFree(base);
            release_image();
            if (e.empty()) e = err;
            return false;
        }
        own = base;
        release_image();   // the weights are on the device
        return true;
    }
    void* own = nullptr;   // the arena `init` allocated

    bool run(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
        if (!arena || nmax <= 0 || canvas.w <= 0 || canvas.h <= 0) {
            fail("image outside the sized range");
            return false;
        }
        const int gx = canvas.w / 16, gy = canvas.h / 16;
        const int64_t n64 = (int64_t) gx * (int64_t) gy;
        if (gx <= 0 || gy <= 0 || (gx & 1) != 0 || (gy & 1) != 0 || n64 > nmax) {
            fail("image outside the sized range");
            return false;
        }
        const int n = (int) n64, m = n / 4;
        const bool pair = (int64_t) patches.size() == (int64_t) n * 1536;   // a video group: the two taps apart
        if (!pair && (int64_t) patches.size() != (int64_t) n * 768) {
            fail("image outside the sized range");
            return false;
        }
        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};
        auto host_tap = [&](const std::string& name, const void* dev, size_t count, bool bf) -> bool {
            if (!tap) return true;
            CK(cudaStreamSynchronize(stream));
            std::vector<float> h(count);
            if (!bf) CK(cudaMemcpy(h.data(), dev, count * 4, cudaMemcpyDeviceToHost));
            else {
                std::vector<uint16_t> b(count);
                CK(cudaMemcpy(b.data(), dev, count * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < count; ++i)
                    h[i] = f16 ? __half2float(__ushort_as_half(b[i])) : __bfloat162float(__ushort_as_bfloat16(b[i]));
            }
            tap(name, h.data(), count);
            return true;
        };
        // a video group's rows are twice as wide: they go to the FFN buffer, which is free until the first layer
        float* in = pair ? g : d_patches;
        CK(cudaMemcpyAsync(in, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, stream));
        if (!gemm_f32(in, pair ? wpatch2 : wpatch, x, n, E, pair ? 1536 : 768)) return false;
        launch_embed_finish(x, bpatch, pos, n, gx, gy, stream);
        launch_rope_table(rope, n, gx, stream);
        if (!host_tap("embed", x, (size_t) n * E, false)) return false;
        const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            const Layer& y = L[l];
            launch_layernorm(x, y.ln1w, y.ln1b, act, f16, n, E, eps, stream);
            if (!gemm16(act, y.wqkv, g, n, 3 * E, E)) return false;
            launch_qkv_epilogue(g, y.bqkv, rope, qh, kh, vh, n, stream);
            launch_attention(qh, kh, vh, act, f16, n, 0, n, D, scale_log2, stream);
            if (!gemm16(act, y.wo, g, n, E, E)) return false;
            launch_bias_residual(x, g, y.bo, n, E, stream);
            if (!host_tap("ffn_inp." + std::to_string(l), x, (size_t) n * E, false)) return false;
            launch_layernorm(x, y.ln2w, y.ln2b, act, f16, n, E, eps, stream);
            if (!gemm16(act, y.wup, g, n, F, E)) return false;
            launch_bias_gelu(g, y.bup, act, f16, n, F, stream);
            if (!gemm16(act, y.wdown, g, n, E, F)) return false;
            launch_bias_residual(x, g, y.bdown, n, E, stream);
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
        }
        launch_layernorm(x, postw, postb, act, f16, n, E, eps, stream);
        if (!host_tap("post_ln", act, (size_t) n * E, true)) return false;
        if (!gemm16(act, wm0, g, m, 4 * E, 4 * E)) return false;
        launch_bias_gelu(g, bm0, act, f16, m, 4 * E, stream);
        if (!gemm16(act, wm2, g, m, proj, 4 * E)) return false;
        launch_bias_copy(g, bm2, d_out, m, proj, stream);
        out.resize((size_t) m * proj);
        CK(cudaMemcpyAsync(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }
};

CudaEncoder::CudaEncoder() : impl_(new Impl) {}
CudaEncoder::~CudaEncoder() = default;

bool CudaEncoder::init(const Mmproj& mp, int max_tokens, std::string& err, const Exl3Rebuild& rebuild) {
    if (impl_->init(mp, max_tokens, err, rebuild)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}

bool CudaEncoder::encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    return impl_->run(patches, canvas, out, tap);
}

bool CudaEncoder::stage(const Mmproj& mp, bool pinned, std::string& err, const Exl3Rebuild& rebuild) {
    return impl_->stage(mp, pinned, err, rebuild);
}
bool CudaEncoder::create(std::string& err) { return impl_->create(err); }
size_t CudaEncoder::weights_bytes() const { return impl_->wbytes; }
size_t CudaEncoder::arena_bytes(int max_tokens) const { return impl_->arena_bytes(max_tokens); }
bool CudaEncoder::attach(void* arena, size_t bytes, int max_tokens, std::string& err) {
    if (impl_->attach(arena, bytes, max_tokens, err)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}
void CudaEncoder::detach() { impl_->detach(); }
size_t CudaEncoder::device_bytes() const { return impl_->arena_size; }
std::string CudaEncoder::last_error() const { return impl_->err; }

}  // namespace basalt::vision
