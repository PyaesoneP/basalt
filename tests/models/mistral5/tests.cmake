# Mistral 5's own tests (BUILD_TESTING), included from tests/tests.cmake when BASALT_MODELS has mistral5.
add_executable(mistral5_kernels_parity tests/models/mistral5/kernels/kernels_parity.cpp)
target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels kernels prefill_mxfp8 ${_gpu_runtime_target})
basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
# the staged share's split on the card against the host's, at every window width
basalt_test(mistral5_stage_split_parity gpu
            SOURCES tests/models/mistral5/kernels/stage_split_parity.cpp
            LIBS mistral5_kernels next_calc ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories} SKIP77 TIMEOUT 120)
# the layered engine's calculations on a small pack
basalt_test(mistral5_calc_test cpu SOURCES tests/models/mistral5/next/calc_test.cpp INCLUDES tests/models/mistral5/next
            LIBS mistral5_calc)
