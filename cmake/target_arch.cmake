# cmake/target_arch.cmake - the two things a build is for: x86-64 and compute capability 12.0 (discrete Blackwell).
# Included right after project() by the root project and by the standalone tools/vision configuration.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  message(FATAL_ERROR "basalt builds for x86-64 (the CPU kernels are AVX2 / AVX-512); this is ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
endif()

foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 120-real / 120a are still 120
  if(NOT _base STREQUAL "120")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': basalt builds for compute capability 12.0 (peer-arch kernels are compiled separately)")
  endif()
endforeach()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions
set(BASALT_CUDA_ARCH_A "120a-real")
message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
