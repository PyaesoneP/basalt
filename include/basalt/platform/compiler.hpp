// include/basalt/platform/compiler.hpp - the compiler- and CPU-specific spellings the host code needs, behind
// one name each, so no source file asks which compiler it is built with.
//
// x86-64 only (the CPU kernels are AVX2 / AVX-512). Every function is inline and maps to the one instruction or
// builtin the compiler gives for it.
#pragma once

#include <cstdint>

#if !defined(__x86_64__)
#error "basalt builds for x86-64"
#endif
#include <immintrin.h>
#include <cpuid.h>

// Marks a function that uses AVX2, FMA and F16C intrinsics in a translation unit built without those flags.
#define BASALT_TARGET_AVX2_FMA_F16C __attribute__((target("avx2,fma,f16c")))

namespace basalt::platform {

/// CPUID leaf `leaf`, subleaf `sub`: r[0..3] = EAX, EBX, ECX, EDX.
inline void cpuid(unsigned leaf, unsigned sub, unsigned (&r)[4]) {
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
}

/// XCR0, which says which register state the OS saves (read only after CPUID reports OSXSAVE).
inline unsigned long long xgetbv0() {
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long) hi << 32) | lo;
}

/// The index of the lowest set bit of a nonzero mask.
inline int ctz32(unsigned m) {
    return __builtin_ctz(m);
}

/// One iteration of a spin wait: `pause`, which yields the pipeline to the core's SMT sibling and takes tens of
/// cycles.
inline void cpu_relax() {
    _mm_pause();
}

/// After the host's stores to memory another agent reads (a GPU kernel polling page-locked RAM, a pool worker), before
/// the store that publishes them: `sfence`, which also drains non-temporal stores.
inline void store_fence() {
    _mm_sfence();
}

/// After the load that saw another agent's flag, before the loads of what the flag covers. x86 keeps loads in program
/// order and needs nothing.
inline void load_fence() {
}

/// A read prefetch of the line at `p` into every cache level (`near`) or into L2 and beyond.
inline void prefetch(const void* p, bool near = true) {
    if (near) _mm_prefetch((const char*) p, _MM_HINT_T0);
    else _mm_prefetch((const char*) p, _MM_HINT_T1);
}

/// The fp32 -> half -> fp32 round trip, round to nearest even, by the compiler's half type.
inline float f16_round(float x) {
    return (float) (_Float16) x;
}

/// Whether this CPU, and the OS saving its AVX-512 state, can run AVX512_BF16 with AVX512BW.
inline bool cpu_has_avx512_bf16() {
    return __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512bw");
}

}  // namespace basalt::platform
