// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Basalt (THIRD_PARTY_LICENSES); changes are in the git history of this file.
// include/basalt/kernels/vendor/exl3/exl3.hpp - EXL3 (exllamav3) quantized weights on the device: the decode GEMV, the routed
// experts, and the full reconstruction for the prompt path.
//
// The format (exllamav3, MIT, turboderp).  A weight with k inputs and n outputs (y = x W) is stored as
//   trellis  int16 [k/16][n/16][16 K]: each 16x16 tile is a tail-biting trellis of 256 K-bit steps read MSB-first
//            from its 8 K uint32 words (little-endian pairs of the int16s).  Step p's state is the 16-bit window that
//            ends at bit (p + 1) K, modulo the tile's 256 K bits; the codebook turns the state into a value:
//              mul1 (cb 2):  fp16(1024 + bytesum(state * 0x83DCD12D)) * fp16(0x1eee) + fp16(0xc931), one FP16 FMA
//              mcg (cb 1):   x = state * 0xCBAC1FED, 3inst (cb 0): x = state * 89226354 + 64248484; then
//                            x = (x & 0x8fff8fff) ^ 0x3b603b60 and the value is the FP16 sum of x's two halves.
//            Step p sits at tile row (p/8 % 4) * 2 + (p & 1) + 8 (p/2 & 1), column p/32 + 8 (p/4 & 1) (the tensor-
//            core fragment order).
//   suh, svh FP16 [k], [n]: the input and output channel scales (signs and magnitudes).
// With H the 128-point Sylvester Hadamard over sqrt(128), applied to each 128 consecutive values:
//   y = H(H(x * suh) W') * svh,   W' the decoded k x n matrix.
//
// Activations enter as F32 or as the engine's q8_1 blocks; the kernels rotate them on the fly (each block rotates
// the slice it reads), so callers keep their existing buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace basalt::kernels::exl3k::exl3 {

/// The weight type the engine's MvJob / WSlot carry for EXL3: their weight pointer is a (host) const Mat*.
constexpr int kTypeEXL3 = 200;

/// One EXL3 matrix, or a column range of one (a view: trellis/svh advanced to its first column, ld the row stride).
struct Mat {
    const uint32_t* trellis = nullptr;   // device; 4-byte aligned
    const uint16_t* suh = nullptr;       // device FP16 bits [k]
    const uint16_t* svh = nullptr;       // device FP16 bits [n]
    int k = 0, n = 0;
    int K = 0;                           // bits per weight, 1..8; or a half-integer code 11..13 (K = code - 10 + 1/2,
                                         // mul1 only: exllamav3 1.6's alternating KA / KA + 1-bit steps, words_of)
    int cb = 2;                          // codebook: 0 3inst, 1 mcg, 2 mul1
    int ld = 0;                          // tiles per 16-row slice in memory (the full matrix's n / 16); 0: n / 16
    // a GGUF's plain matrix instead (a pack whose fmt 1 is BF16): raw = [n][ld] (row r = output r, ld
    // values a row; 0: k), the EXL3 fields unused - the engine sends it to its own kernels, never to these
    int fmt = 0;
    const void* raw = nullptr;
};

/// Half-integer K codes (the main engine's EXL3 packs; the vendor's own packs use 1..8 only): code kHalfBase + KA is
/// K = KA + 1/2, KA 1..3.  A tile's 256 steps then take KA and KA + 1 bits in turn (odd steps the extra bit), so step
/// p's window ends at bit (p + 1) KA + (p + 1) / 2 and the tile holds 4 (2 KA + 1) words.
constexpr int kHalfBase = 10;
inline constexpr bool is_half(int K) { return K > kHalfBase && K <= kHalfBase + 3; }
/// 32-bit words a tile takes at code K.
inline constexpr int words_of(int K) { return K <= 8 ? 8 * K : 4 * (2 * (K - kHalfBase) + 1); }
/// The code of a K given as 2 K (K2 = 2 .. 16 even: K2 / 2; K2 = 3, 5, 7: the half codes); 0 if none.
inline constexpr int code_of_k2(int k2) {
    return (k2 % 2 == 0 && k2 >= 2 && k2 <= 16) ? k2 / 2 : (k2 == 3 || k2 == 5 || k2 == 7) ? kHalfBase + k2 / 2 : 0;
}
/// Trellis bytes of a k x n matrix at K bits (or half code).
inline size_t trellis_bytes(int64_t k, int64_t n, int K) {
    return (size_t) (k / 16) * (size_t) (n / 16) * 4u * (size_t) words_of(K);
}
/// The columns [c0, c0 + nc) of m (c0 and nc multiples of 128: the output rotation's blocks stay whole).
Mat view(const Mat& m, int c0, int nc);
/// Whether the kernels take this matrix (k, n multiples of 128, K 1..8 with cb 0..2, or a half code with cb 2).
bool supported(const Mat& m);

/// y[r] = alpha * (x W)[r] + (bias ? bias[r] : 0).  x: xf (F32) when given, else xq (q8_1 blocks of k values).
/// ncol > 1: as many activations (a verify window's tokens), activation c at xf + c xf_cs / xq + c xq_cs bytes, its
/// y at y + c y_cs - the weights read and decoded once for up to 8 of them, and each y bit for bit its own job's.
struct MvJob {
    const Mat* m = nullptr;
    const float* xf = nullptr;
    const void* xq = nullptr;
    float* y = nullptr;
    const float* bias = nullptr;
    float alpha = 1.0f;
    int ncol = 1;
    size_t xf_cs = 0, xq_cs = 0, y_cs = 0;
};
constexpr int kMaxMvJobs = 8;
constexpr int kMaxMvCols = 16;   // a job's activations at most
bool mv(const MvJob* jobs, int n, cudaStream_t s);
/// The calling thread's launches of mv(), moe_gate_up() and moe_down() read `flag` (a device int) first and do no work
/// while it is non-zero (glmf::set_skip's, which sets it: a pipelined window's tokens past a wrong draft); nullptr (the
/// default): no check.  The flag changes only between launches (skip_gate, on the same stream).
void set_skip(const int* flag);
/// How many pieces mv cuts m's inputs into on the current device (0: not covered) - one piece, and every column's
/// sum is the same whatever columns the job holds (a view's, or the whole matrix's).
int mv_splits(const Mat& m);
/// How many activations a lone job of m can take with its weights read once on the current device (the input split's
/// partials of them in the scratch; 0: not covered) - a caller with more cuts them in runs of this many.
int mv_cols(const Mat& m);

/// Allocates the per-stream scratch of mv / moe / win_experts on the current device (call once per stream before a
/// graph capture; the first use does it otherwise).
bool prepare(cudaStream_t s);
/// n spare scratches on the current device for streams first seen inside a graph capture (the main engine, whose
/// streams are many; call before any capture).
bool prepare_pool(int n);

/// One routed expert's blob: three parts (gate, up, down) at byte offsets from the blob base, each holding the FP16
/// suh, the FP16 svh and the trellis of that matrix.
struct ExpertLayout {
    size_t suh[3] = {0, 0, 0}, svh[3] = {0, 0, 0}, trellis[3] = {0, 0, 0};
    int K[3] = {0, 0, 0};
    int cb = 2;
    int fmt = 0;   // 2: a GGUF's MXFP4 expert (maya-ds4's own kernels): trellis[r] = matrix r's offset, [out][in / 32]
};
/// The routed experts of one token (the engine's device plan: plan_ptr[i] = the blob in VRAM, 0 = not on the device;
/// plan_w[i] its weight).  gate/up over x (n_embd F32) -> clamped swiglu -> h (F32 [k][n_ff], scratch the caller
/// owns), then down over h, the weighted sum in plan order, + cpu_part when *cpu_flag, + sh_out when given -> out.
struct MoeArgs {
    const unsigned long long* plan_ptr = nullptr;
    const float* plan_w = nullptr;
    const float* cpu_part = nullptr;
    const int* cpu_flag = nullptr;
    ExpertLayout lay;
    int k = 8, n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;   // 0: no clamp
};
void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);

/// A verify window's routed experts, each distinct expert read once for all the tokens it serves (after exllamav3's
/// fused MoE, which runs the slots that picked one expert as the rows of one tile): T tokens' plans [T][8] grouped by
/// expert (glmf::moe_win_group: group g's blob at grp_ptr[g], its entries e = t * 8 + i at grp_ent[grp_start[g] ..
/// grp_start[g + 1])), token t's F32 input at x + t x_stride, its output at out + t out_stride (plus the CPU lane's
/// part when cpu_flag[t], plus sh_out's row t) - every token's output is moe_gate_up + moe_down's for it alone, bit for
/// bit.  h [T * 8][n_ff] and part [T * 8][n_embd] are the caller's scratch.
struct WinArgs {
    const unsigned long long* grp_ptr = nullptr;
    const int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    const unsigned long long* plan_ptr = nullptr;   // [T][8]
    const float* plan_w = nullptr;                  // [T][8]
    const float* cpu_part = nullptr;                // [T][n_embd] (rows cpu_stride apart when given)
    size_t cpu_stride = 0;
    const int* cpu_flag = nullptr;                  // [T]
    const float* x = nullptr;
    size_t x_stride = 0;
    float* h = nullptr;
    float* part = nullptr;
    const float* sh_out = nullptr;                  // [T][n_embd] or null
    float* out = nullptr;
    size_t out_stride = 0;
    ExpertLayout lay;
    int T = 0, k = 8, n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;
    // (given) the combine first waits on the device until *wait_ptr == wait_val (the host's answer to the CPU lane's
    // part arrives while the device computes the experts); cpu_flag may be null (no CPU part)
    const unsigned* wait_ptr = nullptr;
    unsigned wait_val = 0;
};
bool win_experts(const WinArgs& a, cudaStream_t s);
/// Whether the current device runs the several-activation kernels (win_experts; mv's ncol > 1): every device does
/// (they take ~10 KB of shared memory a block).
bool several_ok();

/// The prompt path's tensor-core GEMMs (sm_80 and later; mma_supported() says whether this device runs them).
bool mma_supported();
/// A set of n_exp routed experts in VRAM, expert e's blob at wbase + e * stride (the layout in lay), owning the sorted
/// rows [bounds[e], bounds[e + 1]) (device, n_exp + 1 entries); a sorted row's LOCAL row is bounds[e] - row0 + r.
struct SetArgs {
    const uint8_t* wbase = nullptr;
    size_t stride = 0;
    ExpertLayout lay;
    int n_exp = 0;
    const int* bounds = nullptr;
    int row0 = 0;
    int max_rows = 0;   // the most rows one expert of the set has
    int n_embd = 4096, n_ff = 2048;
    float limit = 0.0f;
    // gate / up: the caller's F16 copy of the activations (row_idx picks the rows).  The tiles round F32 to F16 for
    // their shared-memory tile anyway, so the same values come out; this only saves the F32 read of the same rows by
    // every column block of an expert (18-36 reads of 1.8-3.7 MB on a prompt) - MarLin's "small operand cheap".
    const uint16_t* x16 = nullptr;
    int skip_ge = 0;    // (ds4's low-bit GGUF experts) > 0: experts of at least this many rows are the caller's (FP16 GEMMs)
#if defined(BASALT_METAL)   // (only on Metal: keeps the CUDA / HIP struct as it was)
    const int* hbounds = nullptr;   // the same bounds on the host: [n_exp + 1], absolute rows
    int total_rows = 0;             // the set's rows in all
#endif
};
/// h[local row] = FP16 clamped swiglu of gate and up over x[row_idx[local row]] (F32 rows, ldx floats apart).
void set_gate_up(const SetArgs& a, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh, cudaStream_t s);
/// y[local row] = down(h[local row]) (F32 rows, ldy floats apart).
void set_down(const SetArgs& a, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s);
/// Y[r] = beta Y[r] + (X[r] W) for r < rows: one matrix over FP16 rows (ldx), F32 output rows (ldy).
void gemm_rows(const Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s);

/// The full weight in the engine's row layout: dst[r][c] = W[c][r] (n rows of k values), BF16 or F16 bits.
void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s);
/// reconstruct_rows (F16) of `n` matrices of one K in one launch, matrix i's rows ldd[i] values apart at dst[i]: the
/// parts of an expert, each too few blocks to fill the device.  The same bits.
constexpr int kReconSet = 3;
void reconstruct_set(const Mat* m, uint16_t* const* dst, const size_t* ldd, int n, cudaStream_t s);
/// The decoded W' alone in that layout: dst[c][r] = W'[r][c], F16 bits (exactly the decoded values) - for a product
/// that rotates its activations and outputs instead of the weight (x W = H(H(x * suh) W') * svh): rows_rot_f16 before
/// the GEMM, rows_rot_out after it.  No Hadamard over the k x n weight: a plain decode, at the memory's speed.
void reconstruct_inner_rows(const Mat& m, uint16_t* dst, cudaStream_t s);
/// out[r][c] = FP16(H(x_r * suh)[c]) for r < nrows, c < ncols (ncols % 128 == 0), x_r = x[idx ? idx[r] : r] (F32, ldx
/// floats a row): an EXL3 matrix's rotated input rows, as the decode kernels rotate theirs.
void rows_rot_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, const uint16_t* suh, uint16_t* out,
                  cudaStream_t s);
/// y[r][c] = H(y_r)[c] * svh[c] in place for r < nrows, c < ncols (each 128 values one block; ldy floats a row).
void rows_rot_out(float* y, int ldy, int nrows, int ncols, const uint16_t* svh, cudaStream_t s);
/// The decoded W' alone, row-major [k][n] F16 bits (tests).
void reconstruct_inner(const Mat& m, uint16_t* dst, cudaStream_t s);

/// out[r][c] = FP16(x[idx ? idx[r] : r][c]) for r < nrows, c < ncols (x: ldx floats a row): the prompt path's rows of
/// one expert, gathered for its GEMMs.
void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s);

/// The main engine's grouped routed experts (src/kernels/cuda/iq_kernels.cu native_expert_grouped's contract; the
/// other consumer of these kernels never calls this): group g < *n_groups has its blob at grp_ptr[g] (the layout
/// `lay`, one K for its three parts) and
/// the entries [grp_start[g], grp_start[g + 1]); entry m reads token ent_tok[m]'s activation (q8_1 blocks, n_embd / 32
/// a token, from xq) and writes clamped-free swiglu experts' output down(silu(gate x) * up x) to row ent_dst[m] of out
/// (n_embd floats).  g / u: the caller's scratch, cap_entries x n_ff floats each.  `grid_groups` block rows stride over
/// the groups (0: cap_groups).  Each entry's output is the same whatever else its group holds.
struct GrpArgs {
    const unsigned long long* grp_ptr = nullptr;
    const int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    const void* xq = nullptr;
    float* g = nullptr;
    float* u = nullptr;
    float* out = nullptr;
    ExpertLayout lay;
    int64_t cap_groups = 0, cap_entries = 0, grid_groups = 0;
    int n_embd = 0, n_ff = 0;
};
bool grp_experts(const GrpArgs& a, cudaStream_t s);
/// The device-planned tail's experts in one persistent launch (persist_experts): the groups' lists on the device, h (cap x
/// n_ff floats) for the SwiGLU rows, out the down rows at ent_dst. sync: 1 + cap counter words, zero on entry (the launch
/// leaves them zeroed).
struct PersistArgs {
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *ent_dst, *ent_tok;
    const void* xq;   // the route's q8_1 rows
    float* h;
    float* out;
    unsigned int* sync;   // [0] blocks out, [1] the next item, [2..] each group's gate/up items done: n_groups + 2 words
    size_t suh[3], svh[3], tr[3];
    int n_embd, n_ff;
};
bool persist_experts(const PersistArgs& a, int K, int cb, cudaStream_t s);

/// Launch failures of this family since the process started (each is also printed).
int launch_errors();

}  // namespace basalt::kernels::exl3k::exl3
