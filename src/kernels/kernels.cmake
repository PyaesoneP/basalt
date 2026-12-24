# The shared CUDA kernels, the vendored EXL3 family, the CPU expert kernels and the extracted ggml parts.

# Peer-tier compilation: the expert-window decode kernels, the peer prefill mmq/iota kernels and the
# small utility kernels that run on the peer card additionally compile for sm_89 (Ada), so a non-Blackwell
# card can serve as the expert tier. Must be set BEFORE the targets that compile these files are defined.
if(PEER_ADA)
  add_compile_definitions(BASALT_PEER_ADA=1)
  set_source_files_properties(
    src/prefill/moe_mmq.cu
    src/prefill/mmq/mmq_host.cu
    src/prefill/mmq/quantize.cu
    src/prefill/mmq/instances/mmq_q2_0.cu
    src/prefill/mmq/instances/mmq_iq1_s.cu
    src/prefill/mmq/instances/mmq_iq1_m.cu
    src/prefill/mmq/instances/mmq_iq2_xxs.cu
    src/prefill/mmq/instances/mmq_iq2_xs.cu
    src/prefill/mmq/instances/mmq_iq2_s.cu
    src/prefill/mmq/instances/mmq_iq3_xxs.cu
    src/prefill/mmq/instances/mmq_iq3_s.cu
    src/prefill/mmq/instances/mmq_iq4_nl.cu
    src/prefill/mmq/instances/mmq_mxfp4.cu
    src/prefill/mmq/instances/mmq_iq4_xs.cu
    src/prefill/mmq/instances/mmq_q8_0.cu
    src/prefill/mmq/instances/mmq_q5_0.cu
    src/prefill/mmq/instances/mmq_q5_1.cu
    src/prefill/mmq/instances/mmq_q2_k.cu
    src/prefill/mmq/instances/mmq_q3_k.cu
    src/prefill/mmq/instances/mmq_q4_k.cu
    src/prefill/mmq/instances/mmq_q5_k.cu
    src/prefill/mmq/instances/mmq_q6_k.cu
    src/kernels/cuda/iq_kernels.cu
    src/kernels/cuda/quantize_act.cu
    src/kernels/cuda/wait_abort.cu
    src/kernels/cuda/sampler.cu
    src/kernels/cuda/elementwise.cu
    PROPERTIES COMPILE_OPTIONS "--generate-code=arch=compute_89,code=sm_89")
endif()

# EXL3 (exllamav3): the vendored kernel family:
# Project Maya's EXL3 kernels (MIT, v1.1.17; see THIRD_PARTY_LICENSES), namespace- and path-adjusted only. One CUDA
# library for the engine's facade and the tests to link, and the CPU kernels on their own so the CPU pool links them
# without the device code (exl3_cpu.cpp picks its ISA per function with target attributes, so it needs no -m flags).
if(BASALT_EXL3)
  add_library(basalt_exl3_cpu STATIC src/kernels/vendor/exl3/exl3_cpu.cpp)
  target_include_directories(basalt_exl3_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_library(basalt_exl3 STATIC src/kernels/vendor/exl3/exl3.cu)
  target_include_directories(basalt_exl3 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(basalt_exl3 PUBLIC basalt_exl3_cpu ${_gpu_runtime_target})
endif()

# Naive first, each with a parity test against a reference that was itself validated against ggml.  The
# kernels link `artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
# reference is the whole point - a kernel checked against another copy of itself proves nothing.
add_library(kernels STATIC src/kernels/cuda/quantize_act.cu
                        src/kernels/cuda/sampler.cu
                        src/kernels/cuda/logprobs.cu
                        src/kernels/cuda/elementwise.cu
                        src/kernels/cuda/native_mmvq.cu
                        src/kernels/cuda/native_bf16.cu
                        src/kernels/cuda/dequant_bf16.cu
                        src/kernels/cuda/wait_abort.cu
                        src/kernels/cuda/iq_kernels.cu
                        src/kernels/cuda/fp8block.cu
                        src/kernels/cuda/gdn_window.cu
                        src/kernels/cuda/gdn_commit.cu
                        src/kernels/cuda/gdn_prompt.cu
                        src/kernels/cuda/route_tail_skip.cu
                        src/kernels/cuda/router.cu
                        src/kernels/cuda/row_norm.cu
                        src/kernels/cuda/expert_plan.cu
                        src/ngram/ple_reader.cpp)
# The EXL3 facade is always in the engine (native_mmvq's dispatch asks it): without BASALT_EXL3 its stubs report
# enabled() false and every launch throws; the loaders refuse such packs first.
target_sources(kernels PRIVATE src/kernels/cuda/exl3_native.cu)
target_link_libraries(kernels PUBLIC core artifact)
if(BASALT_EXL3)
  target_compile_definitions(kernels PRIVATE BASALT_EXL3=1)
  target_link_libraries(kernels PUBLIC basalt_exl3)
endif()

# Match the pinned llama.cpp CUDA arithmetic contract.
set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# kernels_cpu:
# A SEPARATE LIBRARY from `kernels`, and the AVX-512 flags are set on the SOURCE rather than on the target
# so that they apply only to the TU that needs them.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI);
#   * a TU compiled WITH AVX-512 may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests.
add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp
            src/kernels/cpu/q2_avx2_vnni.cpp)
target_include_directories(kernels_cpu PUBLIC include)
# only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
# `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
set_source_files_properties(src/kernels/cpu/expert.cpp
                            PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the FP8 block matvec: its AVX2 + FMA path (the scalar one is kept for a CPU without them, see fp8block.cpp)
set_source_files_properties(src/kernels/cpu/fp8block.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same Q2_0 rows with the AVX-VNNI instructions, called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/q2_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
find_package(Threads REQUIRED)
target_link_libraries(kernels_cpu PUBLIC Threads::Threads platform)

# ggml, extracted:
#
# The parts of ggml (MIT, llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d) the engine uses, in
# src/kernels/cpu/ggml and src/prefill/mmq: the reference quantizers and the format table, the CPU row dot
# products, and the prompt path's MMQ kernels.  Nothing is fetched at build time.
add_library(ggml_quants STATIC src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(ggml_quants PUBLIC include PRIVATE src/kernels/cpu/ggml)
set_target_properties(ggml_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
# The CPU dot products are built for AVX2 and for AVX-512, each with its own name for the table lookup;
# ggml_cpu_dispatch.cpp picks one at run time (cpu_avx512_ok / cpu_avx2_ok).
set(_ggml_dots_avx2_flags ${_isa_avx2_flags})
set(_ggml_dots_avx512_flags ${_isa_avx512_flags})
foreach(_isa avx2 avx512)
  add_library(ggml_dots_${_isa} OBJECT src/kernels/cpu/ggml/ggml_cpu_dots.c)
  target_include_directories(ggml_dots_${_isa} PRIVATE include src/kernels/cpu/ggml)
  target_compile_options(ggml_dots_${_isa} PRIVATE ${_ggml_dots_${_isa}_flags})
  target_compile_definitions(ggml_dots_${_isa} PRIVATE ggml_get_type_traits_cpu=ggml_get_type_traits_cpu_${_isa}
                             ggml_vec_dot_mxfp8_q8_0_scalar=ggml_vec_dot_mxfp8_q8_0_scalar_${_isa}
                             ggml_mxfp8_q8_0_prep=ggml_mxfp8_q8_0_prep_${_isa}
                             ggml_mxfp8_q8_0_rows=ggml_mxfp8_q8_0_rows_${_isa})
  set_target_properties(ggml_dots_${_isa} PROPERTIES C_STANDARD 11 C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON)
endforeach()
# part of kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/fp8block.cpp src/kernels/cpu/iq_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx512.cpp
                                         src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                         src/kernels/cpu/nvfp4_avx2_dpbusd.cpp
                                         src/kernels/cpu/mxfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2_vnni.cpp
                                         src/kernels/cpu/mxfp4_mx8.cpp
                                         src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/iq_avx2_vnni.cpp
                                         src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp
                                         $<TARGET_OBJECTS:ggml_dots_avx2> $<TARGET_OBJECTS:ggml_dots_avx512>)
if(BASALT_EXL3)
  # the CPU pool's EXL3 experts (native_expert.hpp's NativeFmt with exl3 set); the kernels are the vendored ones
  target_sources(kernels_cpu PRIVATE src/kernels/cpu/exl3_expert.cpp)
  target_compile_definitions(kernels_cpu PRIVATE BASALT_EXL3=1)
  target_link_libraries(kernels_cpu PUBLIC basalt_exl3_cpu)
endif()
# the i-quant rows also use BMI2 (pdep/pext for the sign masks; cpu_avx512_ok requires it)
set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx512_flags};-mbmi2")
set_source_files_properties(src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                            "${_isa_avx512_flags}")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with the AVX-VNNI instructions and BMI2 (pdep for the grid indices), called only behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/iq_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
# the same rows with AVX-VNNI-INT8 (`vpdpbssd`), called only behind cpu_avxvnni_int8_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnniint8_flags}")
# the same rows with AVX-VNNI (`vpdpbusd`), for the AVX2 CPUs without AVX-VNNI-INT8, called behind cpu_avxvnni_ok()
set_source_files_properties(src/kernels/cpu/nvfp4_avx2_dpbusd.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_mx8.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
set_source_files_properties(src/kernels/cpu/mxfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
target_link_libraries(kernels_cpu PUBLIC ggml_quants)
