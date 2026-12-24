// include/basalt/kernels/cpu/exl3_expert.hpp - EXL3 routed experts in the CPU pool (native_expert.hpp's NativeFmt with
// exl3 set; tools/exl3_pack.py packs).  The kernels are src/kernels/vendor/exl3/exl3_cpu.cpp's.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>

namespace basalt::kernels::cpu {

/// Whether this build runs EXL3 experts on the CPU (BASALT_EXL3).
bool exl3_cpu_available() noexcept;
/// ff[t][r] = silu(gate_r . x_t) * (up_r . x_t) for rows [r0, r1) (whole 128-row bands are computed; act[t] = x as
/// n_embd floats).
void exl3_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                  int r1);
/// exl3_gu_rows in its two halves and the product: y[t][r] = gate_r . x_t, or up_r . x_t with `up` (whole 128-row bands
/// are computed), then ff[t][r], holding the gate's rows, into silu(ff[t][r]) * up[t][r].  The same bits.
void exl3_half_rows(const NativeFmt& f, const uint8_t* blob, bool up, const void* const* act, int nt, float* const* y,
                    int r0, int r1);
void exl3_glu(int nt, float* const* ff, const float* const* up, int r0, int r1);
/// out[t][r] = down_r . h_t for rows [r0, r1) (hq[t] = h as n_ff floats).
void exl3_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                    int r1);

}  // namespace basalt::kernels::cpu
