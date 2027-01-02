# mistral5: Mistral 5 Nano (NemoChonk-Nano-95B-A7B). Included from CMakeLists.txt when BASALT_MODELS has it; its tests are
# in tests/models/mistral5/tests.cmake.
add_library(mistral5_kernels STATIC src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/vision.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})
set_target_properties(mistral5_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})

# The layered engine's Mistral 5: its calculations, then what carries them out.
add_library(mistral5_calc STATIC src/models/mistral5/next/calc/spec.cpp src/models/mistral5/next/calc/weights.cpp
  src/models/mistral5/next/calc/memory.cpp src/models/mistral5/next/calc/forward.cpp src/models/mistral5/next/calc/read.cpp
  src/models/mistral5/next/calc/settings.cpp src/models/mistral5/next/calc/vision.cpp)
target_link_libraries(mistral5_calc PUBLIC next_calc mistral5_kernels kernels kernels_blas prefill_mxfp8 core)
add_library(mistral5_act STATIC src/models/mistral5/next/act/experts.cpp src/models/mistral5/next/act/model.cpp
  src/models/mistral5/next/act/reader.cpp src/models/mistral5/next/act/session.cpp src/models/mistral5/next/act/tower.cpp
  src/models/mistral5/next/act/entry.cpp)
target_include_directories(mistral5_act PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(mistral5_act PUBLIC mistral5_calc next_act tiers kernels_cpu tokenizer vision_core ${_gpu_runtime_target})
