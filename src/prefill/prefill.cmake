# The shared prompt-path kernels: MMQ, the peer share and the NVFP4 products.

# MMQ (ggml-cuda) for the prompt path's experts: the kernel, one instance per format the packs use, and the
# activation quantizer; mmq_host.cu holds its few host symbols
set(_mmq_types q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
# the Q2_0 pack's prompt experts on the engine's own int8 kernels (moe_fused.cu)
add_library(mmq STATIC src/prefill/moe_mmq.cu
            src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
# q8_0: the drafter's matrices
foreach(_t IN LISTS _mmq_types)
  target_sources(mmq PRIVATE src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
target_include_directories(mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
target_link_libraries(mmq PUBLIC ggml_quants core ${_gpu_runtime_target})
# multi-GPU: a second card's share of a prompt chunk's routed experts, on the MMQ products
add_library(peer_share STATIC src/prefill/peer_share.cpp)
target_include_directories(peer_share PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(peer_share PUBLIC mmq kernels ${_gpu_runtime_target})
# the prompt experts' NVFP4 products (the codes convert with sm_120a instructions)
add_library(prefill_fp4 STATIC src/prefill/moe_fp4.cu)
set_target_properties(prefill_fp4 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_fp4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_fp4 PUBLIC mmq ${_gpu_runtime_target})
# the prompt experts' MXFP8 and MXFP4 (W4A8) products on the FP8 block-scaled tensor cores
add_library(prefill_mxfp8 STATIC src/prefill/moe_mxfp8.cu)
set_target_properties(prefill_mxfp8 PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(prefill_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(prefill_mxfp8 PUBLIC core ${_gpu_runtime_target})
