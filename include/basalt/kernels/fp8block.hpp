// include/basalt/kernels/fp8block.hpp - FP8 E4M3 weights with one FP32 scale per 128 x 128 block, as a checkpoint stores
// them: the codes row-major ([rows][cols] bytes) and the scales as a [rows / 128][cols / 128] grid.
//   W[r][c] = e4m3_value(codes[r * cols + c]) * scales[(r / 128) * (cols / 128) + c / 128]
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::fp8b {

inline constexpr int64_t kBlock = 128;

/// One E4M3 code (OCP: a sign bit, four exponent bits with bias 7, three mantissa bits; 0x7F and 0xFF are NaN).
float e4m3_value(uint8_t code);

/// y[t * rows + r] = sum over c of W[r][c] * x[t * cols + c], for r in [r0, r1) and t < nt.
/// rows and cols are multiples of 128. Codes must not be NaN. nt may be any count of at least 1.
void matvec_cpu(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, const float* x, int nt, float* y,
                int64_t r0, int64_t r1);

/// The same product for every row on the GPU. codes, scales, x ([nt][cols]) and y ([nt][rows]) are device memory;
/// 1 <= nt <= 8. stream is a cudaStream_t, or null for the default stream.
void matvec_gpu(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, const float* x, int nt, float* y,
                void* stream);

/// The weights as fp16 (prompt path): out[r * cols + c] = half(W[r][c]), rows * cols halves of device memory.
void dequant_f16_gpu(const uint8_t* codes, const float* scales, int64_t rows, int64_t cols, uint16_t* out, void* stream);


/// Routed experts of one layer for a decode window (no router, no shared expert): for each token t,
/// out[t] = sum over k of w[t][k] * down_e(silu(gate_e x_t) * up_e x_t), with e = ids[t][k]. blob[e] is the device address
/// of expert e's blob, laid out as: gate codes [FF][H], up codes [FF][H], down codes [H][FF] (E4M3 bytes), then the FP32
/// scale grids gate [FF/128][H/128], up [FF/128][H/128] and down [H/128][FF/128]. H and FF are multiples of 128.
struct MoeDecodeArgs {
    int64_t H = 0, FF = 0;                  // hidden width and expert width
    int T = 0, K = 0;                       // tokens in the window and routed experts per token
    const float* x = nullptr;               // [T][H] the normalized hidden rows
    const int32_t* ids = nullptr;           // [T][K] expert ids
    const float* wts = nullptr;             // [T][K] routing weights
    const uint8_t* const* blob = nullptr;   // [NE] blob addresses of the experts, device memory
    float* h = nullptr;                     // workspace [T * K][FF]
    float* y = nullptr;                     // workspace [T * K][H]
    float* out = nullptr;                   // [T][H]
    void* stream = nullptr;
};

/// Bytes of one expert's blob. Host-side layout arithmetic, inline so any target that sizes blobs
/// resolves it without linking whichever kernels library happens to define it.
inline size_t moe_blob_bytes(int64_t H, int64_t FF) {
    const size_t codes = (size_t) 3 * H * FF;
    const size_t scales = 4 * (size_t) (2 * (FF / kBlock) * (H / kBlock) + (H / kBlock) * (FF / kBlock));
    return codes + scales;
}
/// Bytes of the workspace the routed-expert call needs for T tokens of K experts.
inline size_t moe_workspace_bytes(int T, int K, int64_t H, int64_t FF) {
    return (size_t) T * K * (FF + H) * sizeof(float);
}
/// The routed experts of a decode window on the GPU (three launches: gate/up with SwiGLU, down, weighted combine).
void moe_decode_gpu(const MoeDecodeArgs& a);

/// One expert's weights as fp16 for the prompt path's GEMMs: dst_gu [2 FF][H] with gate row r at 2r and up row r at 2r + 1
/// (the layout of the existing gate/up dequantizer), dst_d [H][FF]. blob is the expert's device blob.
void dequant_expert_f16(int64_t H, int64_t FF, const uint8_t* blob, uint16_t* dst_gu, uint16_t* dst_d, void* stream);

/// The native-layout grouped form (iq_kernels' native_expert_grouped contract): live group g (g < *n_groups, device
/// memory) has its blob at grp_ptr[g] and entries [grp_start[g], grp_start[g + 1]). Entry e reads token ent_tok[e] of x
/// ([T][H] floats), writes the SwiGLU row h[e][:FF] (workspace, >= entries * FF floats), and its down output goes to row
/// ent_dst[e] of out (H floats each). grid_groups block rows stride over the live groups.
void grouped_native(int64_t H, int64_t FF, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t grid_groups,
                    const float* x, float* h, float* out, void* stream);

/// The layout type id of an FP8 block-128 expert blob (experts.layout: gate, up and down all this type). Not a ggml id:
/// ggml's ids end at GGML_TYPE_COUNT (47) and the EXL3 ids are 160..175.
inline constexpr int kExpertType = 200;
inline bool is_expert_type(int t) noexcept { return t == kExpertType; }

}  // namespace basalt::kernels::fp8b
