// include/basalt/kernels/exl3_native.hpp - EXL3 (exllamav3) matrices in the main engine (tools/exl3_pack.py packs).
//
// A pack's EXL3 matrix has GGUF type 160 + 2 K (162 .. 176; odd = half-integer K) and ne [n_in, n_out].  On the device
// one matrix is one blob: [trellis | suh | svh], each part 256-byte aligned (blob_layout), so the engine's (pointer,
// type, n_in, n_out) is all a kernel needs - the same shape as its other native matrices.  The kernels are the
// vendored ones (src/kernels/vendor/exl3/exl3.cu, include/basalt/kernels/vendor/exl3/exl3.hpp).  Built only with -DBASALT_EXL3=ON;
// without it enabled() is false and every launch throws (the loaders refuse such packs first).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::exl3n {

constexpr int kTypeBase = 160;
/// Whether t is an EXL3 type id (162 .. 176 even, or 163 / 165 / 167).
constexpr bool is_type(int t) {
    const int k2 = t - kTypeBase;
    return (k2 >= 2 && k2 <= 16 && k2 % 2 == 0) || k2 == 3 || k2 == 5 || k2 == 7;
}
/// The kernels' K code of a type (exl3.hpp: K for integer K, 10 + KA for K = KA + 1/2).
constexpr int code_of(int t) {
    const int k2 = t - kTypeBase;
    return k2 % 2 == 0 ? k2 / 2 : 10 + k2 / 2;
}
/// Whether this build runs EXL3 (BASALT_EXL3) on this backend.
bool enabled();
const char* why_not();   // when !enabled(): the reason, for an error message

struct BlobLayout {
    size_t trellis = 0, suh = 0, svh = 0, bytes = 0;   // offsets and the blob size
};
constexpr size_t align256(size_t v) { return (v + 255) & ~(size_t) 255; }
constexpr size_t trellis_bytes(int t, int64_t n_in, int64_t n_out) {
    // (n_in / 16) (n_out / 16) tiles of 256 steps at K2 / 2 bits
    return (size_t) (n_in / 16) * (size_t) (n_out / 16) * 16u * (size_t) (t - kTypeBase);
}
constexpr BlobLayout blob_layout(int t, int64_t n_in, int64_t n_out) {
    BlobLayout b;
    b.trellis = 0;
    b.suh = align256(trellis_bytes(t, n_in, n_out));
    b.svh = b.suh + align256((size_t) n_in * 2);
    b.bytes = b.svh + align256((size_t) n_out * 2);
    return b;
}
/// The host blob of one matrix: trellis bytes, suh (FP16 [n_in]), svh (FP16 [n_out]) into dst (blob_layout(...).bytes).
void pack_host(int t, int64_t n_in, int64_t n_out, const void* trellis, const void* suh, const void* svh, void* dst);

/// Allocates the kernels' per-stream scratch (before a CUDA graph is captured on that stream).  Throws on failure.
void prepare(void* stream);
/// n spare per-stream scratches on the current device (~10 MB each), taken by streams first seen inside a capture.
void prepare_pool(int n);
/// y[c][r] = (x_c W)[r] for ncols activations given as the engine's q8_1 blocks (n_in / 32 a column), y_c n_out apart.
void mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// Two projections of one q8_1 input in one mv launch (dense_tc_pair's EXL3): y0 and y1 for the same ncols
/// activations, each output bitwise the same for every ncols and column as mmvq's.  A job's input split counts the
/// call's jobs of its K and codebook together where an SM keeps three or more of mv's blocks (the vendored
/// mv_split's call_groups): there a job's order can be the call's own rather than its matrix's.
void mmvq_pair(int t0, const void* w0, float* y0, int n_out0, int t1, const void* w1, float* y1, int n_out1,
               const void* x_q8_1, int n_in, int ncols, void* stream);
/// The same from F32 activations (x_c n_in floats apart).
void gemv_f32(int t, const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* stream);
/// The loaders register each device blob with its shape: the row-slice dequantizers (dequant_f16 / dequant_bf16, the
/// prompt path's GEMMs) get the blob pointer and a row range but not the matrix's full size, which places suh and svh.
void register_blob(const void* w, int t, int n_in, int n_out);
void unregister_blob(const void* w);
/// The shape of a registered blob (false: none).
bool blob_shape(const void* w, int& t, int& n_in, int& n_out);
/// dequant_rows of a registered blob for any rows [r0, r0 + nr): the 128-row blocks that cover them are decoded into
/// `tmp` when the range is not 128-aligned (tmp: 128 * n_in halves, or null to require alignment).
void dequant_rows_any(const void* w, uint16_t* dst, bool bf16, int64_t r0, int64_t nr, int64_t n_in, void* stream);
/// Grouped routed experts (iq_kernels.hpp native_expert_grouped's contract) for an EXL3 layer whose parts sit at these
/// offsets in each blob; g / u: cap_entries x n_ff floats of scratch each.
void grouped(int t, const size_t (&suh)[3], const size_t (&svh)[3], const size_t (&tr)[3], int n_embd, int n_ff,
             const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
             const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
             int64_t grid_groups, const void* x_q8_1, float* g, float* u, float* out, void* stream);
/// The device-planned tail's experts as one persistent launch (the IQ / Q tail's structure): gate/up with SwiGLU into h (cap x
/// n_ff floats), then the down rows into out at ent_dst. sync: 1 + cap counter words, zero on entry.
void persistent_experts(int t, const size_t (&suh)[3], const size_t (&svh)[3], const size_t (&tr)[3], int n_embd, int n_ff,
                        const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                        const int32_t* ent_dst, const int32_t* ent_tok, const void* x_q8_1, float* h, float* out,
                        unsigned int* sync, void* stream);
/// One expert of an EXL3 layer (the parts at these offsets in `blob`, a device pointer) as the prompt path's FP16
/// matrices: gu16 [2 n_ff][n_embd] interleaved (row 2r gate row r, row 2r + 1 up row r; iq_dequant_gu_f16's layout)
/// and d16 [n_embd][n_ff].
void dequant_expert_f16(int t, const size_t (&suh)[3], const size_t (&svh)[3], const size_t (&tr)[3], const void* blob,
                        int n_embd, int n_ff, uint16_t* gu16, uint16_t* d16, void* stream);
/// Where the parts of a blob's gate, up and down matrices lie in it.
struct ExpertParts {
    size_t suh[3] = {}, svh[3] = {}, tr[3] = {};
};
inline void dequant_expert(int t, const ExpertParts& at, const void* blob, int n_embd, int n_ff, uint16_t* gu16, uint16_t* d16, void* stream) {
    dequant_expert_f16(t, at.suh, at.svh, at.tr, blob, n_embd, n_ff, gu16, d16, stream);
}
/// Rows [r0, r0 + nr) of W as the engine's row layout (dst[r - r0][i] = W[i][r], F16 or BF16 bits, n_in a row);
/// r0 and nr multiples of 128.
void dequant_rows(int t, const void* w, uint16_t* dst, bool bf16, int n_in, int n_out, int r0, int nr, void* stream);

}  // namespace basalt::kernels::exl3n
