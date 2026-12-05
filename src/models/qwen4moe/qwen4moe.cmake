# QFN (Qwen3.8-Flash-Next) targets. Per-file flags (--use_fast_math) are set in CMakeLists.txt by source path.

# The model's CUDA kernels: GDN, gated residual, QSA, heads, router, shared expert, verify, KV, control vectors.
add_library(model_qwen4moe_kernels STATIC
  src/models/qwen4moe/kernels/ngram.cpp
  src/models/qwen4moe/kernels/dec_moe.cu
  src/models/qwen4moe/kernels/dec_moe_peer_q0_m0.cu
  src/models/qwen4moe/kernels/dec_moe_peer_q0_m1.cu
  src/models/qwen4moe/kernels/dec_moe_peer_q1_m0.cu
  src/models/qwen4moe/kernels/dec_moe_peer_q1_m1.cu
  src/models/qwen4moe/kernels/s_gemv.cu
  src/models/qwen4moe/kernels/router_top10.cu
  src/models/qwen4moe/kernels/rope.cu
  src/models/qwen4moe/kernels/s2_gemv_q8.cu
  src/models/qwen4moe/kernels/s2_expert_grouped.cu
  src/models/qwen4moe/kernels/shared_expert.cu
  src/models/qwen4moe/kernels/gr.cu
  src/models/qwen4moe/kernels/gdn.cu
  src/models/qwen4moe/kernels/qsa.cu
  src/models/qwen4moe/kernels/native_gr_norm.cu
  src/models/qwen4moe/kernels/native_moe.cu
  src/models/qwen4moe/kernels/native_gdn.cu
  src/models/qwen4moe/kernels/native_gr_postops.cu
  src/models/qwen4moe/kernels/native_router.cu
  src/models/qwen4moe/kernels/native_gdn_preprocess.cu
  src/models/qwen4moe/kernels/native_qsa.cu
  src/models/qwen4moe/kernels/native_rope.cu
  src/models/qwen4moe/kernels/native_ple_postops.cu
  src/models/qwen4moe/kernels/native_qsa_indexer.cu
  src/models/qwen4moe/kernels/ple.cu
  src/models/qwen4moe/kernels/kv_q8.cu
  src/models/qwen4moe/kernels/kv_stream.cu
  src/models/qwen4moe/kernels/kv_q4.cu
  src/models/qwen4moe/kernels/fused_gr.cu
  src/models/qwen4moe/kernels/cvec.cu
  src/models/qwen4moe/kernels/qsa_decode_attn.cu
  src/models/qwen4moe/kernels/qsa_dec_attn.cu
  src/models/qwen4moe/kernels/qsa_dec_fused.cu
  src/models/qwen4moe/kernels/q5k_head.cu
  src/models/qwen4moe/kernels/q6k_head.cu
  src/models/qwen4moe/kernels/q80_proxy.cu
  src/models/qwen4moe/kernels/q80_vhead.cu
  src/models/qwen4moe/kernels/qsa_prompt_attn.cu
  src/models/qwen4moe/kernels/fused_gdn.cu
  src/models/qwen4moe/kernels/qsa_select.cu
  src/models/qwen4moe/kernels/verify_kernels.cu
  src/models/qwen4moe/kernels/dense_tc.cu
  src/models/qwen4moe/kernels/mid_chain.cu
  src/models/qwen4moe/kernels/qsa_mid.cu
  src/models/qwen4moe/kernels/hc_fused.cu
  src/models/qwen4moe/kernels/hc8_gr.cu
  src/models/qwen4moe/kernels/f16_bf16.cu)
target_link_libraries(model_qwen4moe_kernels PUBLIC kernels)

# The composed layer: layer and session, the verify windows, the MTP drafter, the conversation state.
add_library(model_qwen4moe_engine STATIC src/models/qwen4moe/decode/layer.cpp src/models/qwen4moe/decode/expert_dispatch.cpp
  src/models/qwen4moe/decode/session.cpp
  src/models/qwen4moe/decode/kv_arena.cpp
  src/models/qwen4moe/decode/layout.cpp
  src/models/qwen4moe/decode/native_head.cpp
  src/models/qwen4moe/decode/native_dense.cpp
  src/models/qwen4moe/decode/verify/batch_capture.cpp
  src/models/qwen4moe/decode/verify/batch_execution.cpp
  src/models/qwen4moe/decode/verify/batch_sessions.cpp
  src/models/qwen4moe/decode/verify/capture.cpp
  src/models/qwen4moe/decode/verify/commit.cpp
  src/models/qwen4moe/decode/verify/cpu_warm.cpp
  src/models/qwen4moe/decode/verify/diagnostics.cpp
  src/models/qwen4moe/decode/verify/execution.cpp
  src/models/qwen4moe/decode/verify/expert_execution.cpp
  src/models/qwen4moe/decode/verify/expert_plan.cpp
  src/models/qwen4moe/decode/verify/expert_resources.cpp
  src/models/qwen4moe/decode/verify/gdn_split.cpp
  src/models/qwen4moe/decode/verify/hc8.cpp
  src/models/qwen4moe/decode/verify/head_split.cpp
  src/models/qwen4moe/decode/verify/lifecycle.cpp
  src/models/qwen4moe/decode/verify/pipeline.cpp
  src/models/qwen4moe/decode/verify/profile.cpp
  src/models/qwen4moe/decode/verify/projection.cpp
  src/models/qwen4moe/decode/verify/record.cpp
  src/models/qwen4moe/decode/verify/record_gdn.cpp
  src/models/qwen4moe/decode/verify/record_head.cpp
  src/models/qwen4moe/decode/verify/record_inputs.cpp
  src/models/qwen4moe/decode/verify/record_layer.cpp
  src/models/qwen4moe/decode/verify/record_moe.cpp
  src/models/qwen4moe/decode/verify/record_qsa.cpp
  src/models/qwen4moe/decode/verify/sampling.cpp
  src/models/qwen4moe/decode/mtp/helpers.cpp
  src/models/qwen4moe/decode/mtp/lifecycle.cpp
  src/models/qwen4moe/decode/mtp/tensors.cpp
  src/models/qwen4moe/decode/mtp/load.cpp
  src/models/qwen4moe/decode/mtp/head.cpp
  src/models/qwen4moe/decode/mtp/forward.cpp
  src/models/qwen4moe/decode/mtp/graphs.cpp
  src/models/qwen4moe/decode/mtp/branches.cpp
  src/models/qwen4moe/decode/mtp/conditional.cpp
  src/models/qwen4moe/decode/mtp/prefill.cpp
  src/models/qwen4moe/decode/mtp/context.cpp
  src/models/qwen4moe/decode/mtp/draft.cpp
  src/models/qwen4moe/decode/mtp/stores.cpp
  src/models/qwen4moe/decode/mtp/batching.cpp
  src/models/qwen4moe/conversation/conversation_snapshot.cpp
  src/models/qwen4moe/conversation/conversation_state.cpp)
target_include_directories(model_qwen4moe_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_qwen4moe_engine PUBLIC core model tiers model_qwen4moe_kernels kernels_cpu ${_gpu_runtime_target})

# The prompt path: batched prompt processing (tensor-core GEMMs through cuBLAS).
add_library(model_qwen4moe_prefill STATIC src/models/qwen4moe/prefill/gemm.cu src/models/qwen4moe/prefill/kernels.cu
  src/models/qwen4moe/prefill/lifecycle.cpp
  src/models/qwen4moe/prefill/refill.cpp
  src/models/qwen4moe/prefill/layout.cpp
  src/models/qwen4moe/prefill/projection.cpp
  src/models/qwen4moe/prefill/draft_kv.cpp
  src/models/qwen4moe/prefill/peer.cpp
  src/models/qwen4moe/prefill/pipeline.cpp
  src/models/qwen4moe/prefill/statistics.cpp
  src/models/qwen4moe/prefill/run.cpp
  src/models/qwen4moe/prefill/inputs.cpp
  src/models/qwen4moe/prefill/ple.cpp
  src/models/qwen4moe/prefill/stream.cpp
  src/models/qwen4moe/prefill/ahead.cpp
  src/models/qwen4moe/prefill/layer.cpp
  src/models/qwen4moe/prefill/gdn.cpp
  src/models/qwen4moe/prefill/qsa.cpp
  src/models/qwen4moe/prefill/shared_expert.cpp
  src/models/qwen4moe/prefill/routing.cpp
  src/models/qwen4moe/prefill/cpu_experts.cpp
  src/models/qwen4moe/prefill/experts.cpp
  src/models/qwen4moe/prefill/expert_fused.cpp
  src/models/qwen4moe/prefill/expert_mmq.cpp
  src/models/qwen4moe/prefill/expert_fp4.cpp
  src/models/qwen4moe/prefill/expert_fp16.cpp
  src/models/qwen4moe/prefill/peer_experts.cpp
  src/models/qwen4moe/prefill/expert_stream.cpp
  src/models/qwen4moe/prefill/combine.cpp
  src/models/qwen4moe/prefill/handoff.cpp)
target_include_directories(model_qwen4moe_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(model_qwen4moe_prefill PUBLIC model_qwen4moe_engine ${_gpu_blas_target} CUDA::cublasLt ${_gpu_runtime_target})
