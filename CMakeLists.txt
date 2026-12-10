# basalt: a local inference engine for one NVIDIA GPU.
cmake_minimum_required(VERSION 3.24)
# The compute capability defaults to 120 after project(): cmake/target_arch.cmake sets it there when the caller named
# none.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_basalt_cuda_arch_default ON)
endif()
project(basalt VERSION 0.6.0 LANGUAGES C CXX CUDA)
include(cmake/target_arch.cmake)
add_compile_definitions(BASALT_VERSION="${PROJECT_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(BUILD_TESTING "Build the tests and parity programs" OFF)
# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
# Optional peer architectures: building the peer-tier kernels for sm_89 (Ada) in addition to sm_120
# allows a non-Blackwell card to serve as the expert tier, but adds build time.
option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)
# EXL3 (exllamav3) weights: the vendored kernel family and the engine lanes that run it (dense, head, routed experts,
# prefill). ON by default; the engines' loaders refuse EXL3 tensors when the build has it OFF (exl3_native.hpp's
# enabled() is false and every launch throws).
option(BASALT_EXL3 "EXL3 (exllamav3) weights in the main engine (tools/exl3_pack.py packs)" ON)
if(BUILD_TESTING)
  enable_testing()
endif()

# The test registration helpers: every test carries a cpu or gpu label.
include(cmake/testing.cmake)

# the CUDA language gives the .cu compile rules but not the imported targets, so `CUDA::cudart` is brought in
# explicitly for the host-side programs that call the runtime themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# When PEER_ADA is enabled, peer kernels (Q8_1/Q2_0 expert rows, standard CUDA) additionally compile
# for sm_89 (Ada) so a non-Blackwell card can serve as the expert tier.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: 12.0.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
  message(FATAL_ERROR "CUDA ${CMAKE_CUDA_COMPILER_VERSION}: basalt needs CUDA 13.0 or newer")
endif()
message(STATUS "basalt: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
set(_gpu_runtime_target CUDA::cudart)
set(_gpu_blas_target CUDA::cublas)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)

# BASALT_MODELS: which models this build contains (required).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)

# The vector-extension flags per file. The run-time probe decides which of these objects runs.
set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set(_isa_avx2_flags "-mavx2;-mfma;-mf16c")
set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2")
# -mno-avx512f keeps the file below EVEX under a global -march=native: there vpdpbssd lands on ymm16+, which
# only its AVX10.2 form encodes, so the assembler refuses it or emits an instruction AVX-512 CPUs do not run.
set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")

# The libraries and programs, one file per area. They are include()d rather than add_subdirectory()'d: per-file compile
# flags (set_source_files_properties) reach only the targets of their own directory scope, and paths stay relative to
# this directory.
include(src/artifact/artifact.cmake)
include(src/model/model.cmake)
include(src/core/core.cmake)
include(src/kernels/kernels.cmake)
include(src/spec/spec.cmake)
include(src/prefill/prefill.cmake)
include(src/program/program.cmake)

# Each model built (cmake/models.cmake) is one folder, src/models/<arch>, with its own <arch>.cmake.
foreach(_m IN LISTS BASALT_MODELS)
  include(src/models/${_m}/${_m}.cmake)
endforeach()

if(BUILD_TESTING)
  include(tests/tests.cmake)
endif()
