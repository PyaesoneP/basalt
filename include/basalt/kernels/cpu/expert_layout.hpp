// include/basalt/kernels/cpu/expert_layout.hpp - where each routed expert lives in the model's `experts` section.
//
// The experts keep their raw GGUF slices, so the blob size and the formats change from layer to layer; the
// `experts.layout` section says how.  Everything that touches an expert blob - the arena, the VRAM tier, the prompt
// path, the CPU pool, the GPU window - asks this table.
#pragma once

#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {

struct ExpertLayout {
    bool native = false;
    int64_t n_layers = 0, n_expert = 0;
    std::vector<NativeFmt> fmt;           ///< per layer
    std::vector<uint64_t> offset, bytes;  ///< per layer: where its 512 blobs start, bytes per blob
    int version = 0;                      ///< the layout header's version (0 = none given)
    uint64_t max_blob = 0;
    uint64_t total = 0;                   ///< the experts section's size
    /// EXL3 packs (expert layout v8): each expert is its checkpoint region, copied into the pack's experts.exl3 section.
    /// Expert (l, e) is the region at ext_off[l * n_expert + e] of file ext_paths[ext_file[...]] (the pack), and the
    /// blob is its three roles' ranges [role_at[3l+r], +role_n[3l+r)) (gate / up / down) one after another.  The v8
    /// text's last columns fill the role ranges; the `experts.idx` section's text fills the rest
    /// (expert_layout_load_index).  Empty otherwise.
    std::vector<std::string> ext_paths;
    std::vector<uint64_t> ext_off;
    std::vector<uint16_t> ext_file;
    std::vector<uint64_t> role_at, role_n;
    bool is_exl3() const { return !role_at.empty(); }   ///< the layout's last columns are the EXL3 role ranges
    bool extents() const { return !ext_off.empty(); }   ///< ... and expert_layout_load_index filled the regions

    uint64_t blob_bytes(int64_t layer) const { return bytes[(size_t) layer]; }
    uint64_t layer_offset(int64_t layer) const {
        return offset[(size_t) layer];
    }
    uint64_t blob_offset(int64_t layer, int64_t expert) const {
        return layer_offset(layer) + (uint64_t) expert * blob_bytes(layer);
    }
};

/// Whether this CPU (and its OS) runs the AVX2 kernels (AVX, AVX2, FMA, F16C): the floor of every expert kernel
/// (q2_avx2.cpp, iq_avx2.cpp, and the ggml dot products).
bool cpu_avx2_ok();
/// Whether this CPU (and its OS) also has the 256-bit AVX-VNNI instructions (`vpdpwssd`, `vpdpbusd`) and BMI2.
bool cpu_avxvnni_ok();
/// Whether this CPU (and its OS) also has the 256-bit AVX-VNNI-INT8 instructions (`vpdpbssd`).
bool cpu_avxvnni_int8_ok();
/// Whether this CPU runs the engine's CPU expert kernels at all: AVX2.
inline bool cpu_kernels_ok() { return cpu_avx2_ok(); }
/// Whether a layer of this ggml type runs on the engine's own Q2_0 kernels.
inline bool q2_native_kernels(int type) { return type == 42 && cpu_kernels_ok(); }
/// The CPU's brand string (CPUID 0x80000002..4), for messages; "unknown" when it has none.
std::string cpu_name();

/// The process-wide layout (empty until `expert_layout_load_text` succeeds).
const ExpertLayout& expert_layout();
/// Loads the layout from its text (the model's `experts.layout` section: "# experts vN: ..." then one line per layer,
/// `layer gu_type d_type offset blob_bytes`, from v7 then `swiglu up_type`; from v8, for EXL3 layers, then the
/// parts' byte offsets in the blob (suh, svh, trellis for gate, up, down) and each role's (start, bytes) in the
/// safetensors region; further columns are ignored).  A newer version is refused.
/// `n_embd` / `n_ff` / `swiglu_limit`: the model's expert geometry. `relu2_cap` > 0: every layer is gateless MXFP4
/// experts, blob [up | down], h = relu(c tanh(u / c))^2 with c = relu2_cap, against MXFP8 activations
/// (native_fmt_mxfp4_mx8).
bool expert_layout_load_text(const std::string& text, int64_t n_layers, int64_t n_expert, std::string& err,
                             int64_t n_embd, int64_t n_ff, float swiglu_limit = 0.f, float relu2_cap = 0.f);
/// The newest layout version this engine reads.
inline constexpr int kExpertLayoutVersion = 8;   // v6: NVFP4 scale tail; v7: up_type; v8: EXL3 part offsets and roles
/// The `experts.idx` section's text of a v8 (EXL3) pack, after expert_layout_load_text: a `# basalt exl3 experts v2`
/// header, then `l e offset` per expert region, the offset in the pack's `experts.exl3` section, which is
/// [regions_offset, + regions_bytes) of the file `path` (tools/convert/checkpoint_exl3.py).  A pack that needs it and
/// lacks it never loads (expert_layout_load_text leaves the extents empty; the loader asks).
bool expert_layout_load_index(const std::string& text, const std::string& path, uint64_t regions_offset,
                              uint64_t regions_bytes, std::string& err);

}  // namespace basalt::kernels::cpu
