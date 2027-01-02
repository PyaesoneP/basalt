# qwen4exp: the Qwen3.8-Flash-Next and Qwen4-35B-A3B packs supported by basalt-next.
# Full FP8 qwen4moe packs are a known unsupported format.

# Match the pinned llama.cpp CUDA arithmetic contract for these kernels.
set_source_files_properties(
    src/models/qwen4exp/kernels/native_gr_norm.cu
    src/models/qwen4exp/kernels/native_moe.cu
    src/models/qwen4exp/kernels/native_gdn.cu
    src/models/qwen4exp/kernels/native_gr_postops.cu
    src/models/qwen4exp/kernels/native_router.cu
    src/models/qwen4exp/kernels/native_gdn_preprocess.cu
    src/models/qwen4exp/kernels/native_qsa.cu
    src/models/qwen4exp/kernels/native_rope.cu
    src/models/qwen4exp/kernels/native_ple_postops.cu
    src/models/qwen4exp/kernels/native_qsa_indexer.cu
    src/models/qwen4exp/kernels/qsa_dec_fused.cu
    src/models/qwen4exp/kernels/q5k_head.cu
    src/models/qwen4exp/kernels/q6k_head.cu
    src/models/qwen4exp/kernels/q80_proxy.cu
    src/models/qwen4exp/kernels/q80_vhead.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

# The model's CUDA kernels: GDN, gated residual, QSA, heads, router, shared expert, verify, KV, control vectors.
add_library(model_qwen4exp_kernels STATIC
  src/models/qwen4exp/kernels/ngram.cpp
  src/models/qwen4exp/kernels/dec_moe.cu
  src/models/qwen4exp/kernels/s_gemv.cu
  src/models/qwen4exp/kernels/router_top10.cu
  src/models/qwen4exp/kernels/rope.cu
  src/models/qwen4exp/kernels/s2_gemv_q8.cu
  src/models/qwen4exp/kernels/s2_expert_grouped.cu
  src/models/qwen4exp/kernels/shared_expert.cu
  src/models/qwen4exp/kernels/gr.cu
  src/models/qwen4exp/kernels/gdn.cu
  src/models/qwen4exp/kernels/qsa.cu
  src/models/qwen4exp/kernels/native_gr_norm.cu
  src/models/qwen4exp/kernels/native_moe.cu
  src/models/qwen4exp/kernels/native_gdn.cu
  src/models/qwen4exp/kernels/native_gr_postops.cu
  src/models/qwen4exp/kernels/native_router.cu
  src/models/qwen4exp/kernels/native_gdn_preprocess.cu
  src/models/qwen4exp/kernels/native_qsa.cu
  src/models/qwen4exp/kernels/native_rope.cu
  src/models/qwen4exp/kernels/native_ple_postops.cu
  src/models/qwen4exp/kernels/native_qsa_indexer.cu
  src/models/qwen4exp/kernels/ple.cu
  src/models/qwen4exp/kernels/kv_q8.cu
  src/models/qwen4exp/kernels/kv_stream.cu
  src/models/qwen4exp/kernels/kv_q4.cu
  src/models/qwen4exp/kernels/fused_gr.cu
  src/models/qwen4exp/kernels/cvec.cu
  src/models/qwen4exp/kernels/qsa_decode_attn.cu
  src/models/qwen4exp/kernels/qsa_dec_attn.cu
  src/models/qwen4exp/kernels/qsa_dec_fused.cu
  src/models/qwen4exp/kernels/q5k_head.cu
  src/models/qwen4exp/kernels/q6k_head.cu
  src/models/qwen4exp/kernels/q80_proxy.cu
  src/models/qwen4exp/kernels/q80_vhead.cu
  src/models/qwen4exp/kernels/qsa_prompt_attn.cu
  src/models/qwen4exp/kernels/fused_gdn.cu
  src/models/qwen4exp/kernels/qsa_select.cu
  src/models/qwen4exp/kernels/verify_kernels.cu
  src/models/qwen4exp/kernels/dense_tc.cu
  src/models/qwen4exp/kernels/mid_chain.cu
  src/models/qwen4exp/kernels/qsa_mid.cu
  src/models/qwen4exp/kernels/hc_fused.cu
  src/models/qwen4exp/kernels/hc_fused_2048.cu
  src/models/qwen4exp/kernels/hc8_gr.cu
  src/models/qwen4exp/kernels/f16_bf16.cu)
target_link_libraries(model_qwen4exp_kernels PUBLIC kernels kernels_cpu)

# The prompt path's tensor-core GEMMs through cuBLAS.
add_library(model_qwen4exp_prompt_kernels STATIC src/models/qwen4exp/prefill/kernels.cu)
target_include_directories(model_qwen4exp_prompt_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_gpu_include_directories})
target_link_libraries(model_qwen4exp_prompt_kernels PUBLIC model_qwen4exp_kernels ${_gpu_runtime_target})

# The layered engine's Qwen4 family: its calculations, then what carries them out.
add_library(qwen4exp_calc STATIC
    src/models/qwen4exp/next/calc/draft.cpp src/models/qwen4exp/next/calc/memory.cpp src/models/qwen4exp/next/calc/settings.cpp src/models/qwen4exp/next/calc/spec.cpp src/models/qwen4exp/next/calc/steering.cpp
    src/models/qwen4exp/next/calc/weights.cpp src/models/qwen4exp/next/calc/window.cpp src/models/qwen4exp/next/calc/staging.cpp
    src/models/qwen4exp/next/calc/state.cpp src/models/qwen4exp/next/calc/ngrams.cpp
    src/models/qwen4exp/next/calc/read.cpp src/models/qwen4exp/next/calc/read_sizes.cpp src/models/qwen4exp/next/calc/expert_rows.cpp
    src/models/qwen4exp/next/calc/ahead.cpp src/models/qwen4exp/next/calc/warm.cpp src/models/qwen4exp/next/calc/pictures.cpp)
target_link_libraries(qwen4exp_calc PUBLIC next_calc vision_core model_qwen4exp_kernels model_qwen4exp_prompt_kernels prefill_fp4 kernels kernels_blas kernels_cpu core)
add_library(qwen4exp_act STATIC src/models/qwen4exp/next/act/model.cpp src/models/qwen4exp/next/act/ngrams.cpp src/models/qwen4exp/next/act/vector_file.cpp
    src/models/qwen4exp/next/act/ahead.cpp src/models/qwen4exp/next/act/warm.cpp src/models/qwen4exp/next/act/tower.cpp
    src/models/qwen4exp/next/act/experts.cpp src/models/qwen4exp/next/act/reader.cpp src/models/qwen4exp/next/act/ngram_slices.cpp src/models/qwen4exp/next/act/session.cpp src/models/qwen4exp/next/act/entry.cpp)
target_link_libraries(qwen4exp_act PUBLIC qwen4exp_calc next_act tiers kernels_cpu tokenizer vision_cuda ${_gpu_runtime_target})
