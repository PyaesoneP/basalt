# qwen4exp's tests and parity programs.

# which --kv formats run with batch slots, and the refusal for the rest (host only)
basalt_test(qwen4exp_kv_batch_test cpu
            SOURCES tests/models/qwen4exp/cli/kv_batch_test.cpp
            LIBS warnings
            INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src)

# the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
basalt_test(qsa_prompt_attn_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp
            LIBS model_qwen4exp_kernels CUDA::cudart
            INCLUDES ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
            ARGS 32768 2048 1
            SKIP77
            TIMEOUT 300)

# the top-k's active-block bound against
# the capacity rule, selected ids bitwise
basalt_test(qsa_topk_active_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_topk_active_parity.cpp
            LIBS model_qwen4exp_kernels CUDA::cudart
            INCLUDES ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
            SKIP77)

basalt_test(file_expert_source_test cpu
            SOURCES tests/core/file_expert_source_test.cpp
            LIBS model_qwen4exp_engine
            TIMEOUT 60)
basalt_test(read_ahead_test cpu SOURCES tests/core/read_ahead_test.cpp LIBS model_qwen4exp_engine)
basalt_cpu_test(NAME read_ahead_test_small COMMAND read_ahead_test small)
basalt_cpu_test(NAME read_ahead_test_plain COMMAND read_ahead_test plain)
basalt_cpu_test(NAME read_ahead_test_plain_small COMMAND read_ahead_test small plain)
set_tests_properties(read_ahead_test read_ahead_test_small read_ahead_test_plain read_ahead_test_plain_small
                     PROPERTIES TIMEOUT 60)
basalt_test(ram_rerank_test cpu SOURCES tests/core/ram_rerank_test.cpp LIBS model_qwen4exp_engine TIMEOUT 60)
basalt_gpu_test(NAME ram_rerank_swap_test COMMAND ram_rerank_test swap)
set_tests_properties(ram_rerank_swap_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
if(BASALT_EXL3)
# turboderp's EXL3 n-gram table, an EXL3 pack's ngram section, through PleTable's direct reads (run by hand: needs the
# pack and its .rows, tools/exl3_ref.py ngram-rows)
add_executable(exl3_ngram_test tests/exl3/exl3_ngram_test.cpp)
target_link_libraries(exl3_ngram_test PRIVATE model_qwen4exp_kernels core)
endif()

# the learned expert profile (--expert-profile-save): its order and file format (CPU only)
basalt_test(expert_profile_save_test cpu
            SOURCES tests/core/expert_profile_save_test.cpp
            LIBS model_qwen4exp_engine
            TIMEOUT 60)

# the shape check over a synthetic weight table: the canonical shapes pass, one wrong dimension or form fails
basalt_test(layout_check_test cpu SOURCES tests/core/layout_check_test.cpp LIBS model_qwen4exp_engine core)
# the expert layout text: real models' layouts and the refusals
add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
target_link_libraries(expert_layout_test PRIVATE model_qwen4exp_engine)
basalt_cpu_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
basalt_test(conversation_validation_test cpu
            SOURCES tests/core/conversation_validation_test.cpp
            LIBS model_qwen4exp_engine)
set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
# the disk tier: write, match, cut reads (queued and from the file, in a fresh store), corruption, identity, budget
basalt_test(conversation_store_test cpu SOURCES tests/core/conversation_store_test.cpp LIBS model_qwen4exp_engine)
set_tests_properties(conversation_store_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
# The transfer-failure paths are reached by GNU ld's --wrap, which symbolizes the runtime calls.
add_executable(conversation_transfer_test tests/core/conversation_validation_test.cpp)
target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
target_link_options(conversation_transfer_test PRIVATE
-Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
-Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
target_link_libraries(conversation_transfer_test PRIVATE model_qwen4exp_engine)
basalt_cpu_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
basalt_test(conversation_snapshot_test gpu
            SOURCES tests/core/conversation_snapshot_test.cpp
            LIBS model_qwen4exp_engine
            SKIP77
            TIMEOUT 120)
# the prompt-time layer split's state moves (a layer range into a prompt session, back, into a checkpoint)
basalt_test(prompt_split_state_test gpu
            SOURCES tests/core/prompt_split_state_test.cpp
            LIBS model_qwen4exp_engine
            SKIP77
            TIMEOUT 300)
# the .basalt reader: table, meta JSON, the GGUF view of the source tensors, the layout text, the hc8 table
basalt_test(model_file_test cpu SOURCES tests/core/model_file_test.cpp LIBS model_qwen4exp_engine TIMEOUT 60)
# the elastic-KV regrow publishes only refills whose copies landed (host only)
add_executable(qwen4exp_regrow_refill_test tests/models/qwen4exp/serve/regrow_refill_test.cpp)
target_include_directories(qwen4exp_regrow_refill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen4exp_regrow_refill_test PRIVATE warnings)
basalt_cpu_test(NAME qwen4exp_regrow_refill_test COMMAND qwen4exp_regrow_refill_test)
# a PLE key held unquantized in the dense index stays in the arena; a quantized key row loads as before
basalt_test(native_dense_ple_key_test gpu
            SOURCES tests/core/native_dense_ple_key_test.cpp
            LIBS model_qwen4exp_engine models
            SKIP77
            TIMEOUT 60)
# per-layer admission on a sized cache starts each layer in its own range
basalt_test(expert_cache_per_layer_test gpu
            SOURCES tests/core/expert_cache_per_layer_test.cpp
            LIBS model_qwen4exp_engine
            SKIP77
            TIMEOUT 60)
basalt_test(expert_cache_segmented_test gpu
            SOURCES tests/core/expert_cache_segmented_test.cpp
            LIBS model_qwen4exp_engine
            SKIP77
            TIMEOUT 60)
# a failed batch fill drains the accepted copies before a slot is reused (fault injection, Linux only)
add_executable(expert_cache_fill_failure_test tests/core/expert_cache_fill_failure_test.cpp)
target_link_libraries(expert_cache_fill_failure_test PRIVATE model_qwen4exp_engine)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_compile_definitions(expert_cache_fill_failure_test PRIVATE BASALT_TEST_FILL_FAILURE=1)
  target_link_options(expert_cache_fill_failure_test PRIVATE
    -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize -Wl,--wrap=cudaDeviceSynchronize)
endif()
_basalt_labelled_test(gpu NAME expert_cache_fill_failure_test COMMAND expert_cache_fill_failure_test)
set_tests_properties(expert_cache_fill_failure_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
basalt_test(file_expert_homes_test gpu
            SOURCES tests/core/file_expert_homes_test.cpp
            LIBS model_qwen4exp_engine
            SKIP77
            TIMEOUT 120)
basalt_test(file_expert_repin_test gpu
            SOURCES tests/core/file_expert_repin_test.cpp
            LIBS model_qwen4exp_engine
            SKIP77
            TIMEOUT 120)

basalt_gpu_test(NAME generate_prompt_test
              COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/generate_prompt_test.py
                      --engine $<TARGET_FILE:basalt>
                      --model ${CMAKE_CURRENT_SOURCE_DIR}/models/Qwen3.8-FN-NVFP4.basalt)
set_tests_properties(generate_prompt_test PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
# the decode GDN block against the per-stage verify kernels, bitwise (synthetic, GPU, no model; --bench)
basalt_test(dec_gdn_parity gpu
            SOURCES tests/models/qwen4exp/kernels/dec_gdn_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            SKIP77)
# a GDN layer split by key-head group across two cards against the whole layer and a CPU reference (synthetic, GPU,
# no model; --bench)
basalt_test(gdn_head_split_parity gpu
            SOURCES tests/models/qwen4exp/kernels/gdn_head_split_parity.cpp
            LIBS model_qwen4exp_kernels artifact ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            SKIP77)
# the peer table update by kernel and the counter zeroing against the span copy and memset they replace, bitwise
# (GPU, synthetic, no model; --bench times each behind a burst of expert copies on another stream)
basalt_test(dm_table_put_parity gpu
            SOURCES tests/models/qwen4exp/kernels/dm_table_put_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            SKIP77)
# the residency-biased router against native_router (lambda 0, bitwise) and a double-precision CPU rule (GPU, synthetic,
# no model; --bench times it beside the native router)
basalt_test(route_prior_parity gpu
            SOURCES tests/models/qwen4exp/kernels/route_prior_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            SKIP77)
# the overlapped windows kernels: the list copy of a stage snapshot against a CPU copy, and the flag raised behind a
# stream writes (GPU, synthetic, no model; --bench)
basalt_test(pair_snapshot_parity gpu
            SOURCES tests/models/qwen4exp/kernels/pair_snapshot_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            SKIP77)
# dense_tc (DEC_DTC) against native_mmvq: its columns' T contract bitwise, its error vs the dp4a kernels
basalt_test(dense_tc_parity gpu
            SOURCES tests/models/qwen4exp/kernels/dense_tc_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            SKIP77)
# the DEC_COMMIT launches against the commit graph's per-layer calls, bitwise (synthetic, GPU; --bench)
basalt_test(dec_commit_parity gpu
            SOURCES tests/models/qwen4exp/kernels/dec_commit_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
basalt_gpu_test(NAME dec_commit_finisher COMMAND dec_commit_parity --finisher)
basalt_gpu_test(NAME dec_commit_lazy COMMAND dec_commit_parity --lazy)
# the prompt path's chunked DeltaNet recurrence against the token-serial kernel before it and a double-precision
# CPU reference, output and state (GPU, synthetic, no model; --bench adds timings)
add_executable(gdn_chunk_parity tests/models/qwen4exp/prefill/gdn_chunk_parity.cu)
target_link_libraries(gdn_chunk_parity PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
target_include_directories(gdn_chunk_parity PRIVATE ${CMAKE_SOURCE_DIR}/include)
basalt_gpu_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity)
# the hyper-connection reads and prompt-path products on matrices held only as 8-bit copies
# against the bf16 ones (GPU, synthetic, no model; --bench adds timings)
basalt_test(hc8_parity gpu
            SOURCES tests/models/qwen4exp/kernels/hc8_parity.cpp
            LIBS model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
# native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the separate launches (GPU, synthetic,
# no model; --bench adds timings of a window's calls in a graph)
basalt_test(native_grouped_parity gpu
            SOURCES tests/models/qwen4exp/kernels/native_grouped_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
# dec_moe_glue (plan built inside, gate/up pair kernel, SwiGLU, down) bitwise vs native_expert_grouped, every covered pair
basalt_gpu_test(NAME native_grouped_parity_glue COMMAND native_grouped_parity --glue)
set_tests_properties(native_grouped_parity_glue PROPERTIES TIMEOUT 300)
# a layer whose gate and up rows differ in type: the decode kernels per half bitwise vs the uniform ones, the persistent
# kernel vs grouped, the CPU tier vs its row kernels, all against a double reference
basalt_test(mixed_gu_parity gpu
            SOURCES tests/models/qwen4exp/kernels/mixed_gu_parity.cpp
            LIBS model_qwen4exp_kernels kernels_cpu ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            TIMEOUT 300)
basalt_test(shared_expert_parity gpu
            SOURCES tests/models/qwen4exp/kernels/shared_expert_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

# the MoE half of a decode layer: the engine's launch sequence against the persistent experts kernel (GPU, synthetic)
add_executable(pk_moe_bench tests/models/qwen4exp/kernels/pk_moe_bench.cpp)
target_include_directories(pk_moe_bench PRIVATE ${_gpu_include_directories})
target_link_libraries(pk_moe_bench PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})

basalt_test(hc_fused_parity gpu
            SOURCES tests/models/qwen4exp/kernels/hc_fused_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20 1 8 --check-only --stress 200)
basalt_test(mid_chain_parity gpu
            SOURCES tests/models/qwen4exp/kernels/mid_chain_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20
            SKIP77
            TIMEOUT 600)
# mid_chain with one SM held (mid_chain_parity --hold), built with a short wait bound: below it the launch waits for the
# release and is bitwise, past it the waits give up through the abort word instead of trapping
add_executable(mid_chain_hold tests/models/qwen4exp/kernels/mid_chain_parity.cpp src/models/qwen4exp/kernels/mid_chain.cu)
target_include_directories(mid_chain_hold PRIVATE ${_gpu_include_directories})
target_compile_definitions(mid_chain_hold PRIVATE MKB_NS=200000000ull)
target_link_libraries(mid_chain_hold PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mid_chain_hold COMMAND mid_chain_hold 1 --hold 50)
basalt_gpu_test(NAME mid_chain_hold_abort COMMAND mid_chain_hold 1 --hold 600)
set_tests_properties(mid_chain_hold mid_chain_hold_abort PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
basalt_test(qsa_mid_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_mid_parity.cpp
            LIBS model_qwen4exp_kernels ggml_quants ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            SKIP77
            TIMEOUT 600)
basalt_test(gr_parity gpu
            SOURCES tests/models/qwen4exp/kernels/gr_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

basalt_test(gdn_parity gpu
            SOURCES tests/models/qwen4exp/kernels/gdn_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

basalt_test(s2_gemv_q8_parity gpu
            SOURCES tests/models/qwen4exp/kernels/s2_gemv_q8_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)
# the decode QSA top-k and the greedy argmax on thread-block clusters vs the one-CTA kernels, bitwise,
# captured in a graph too (GPU, synthetic, no model; skips without cluster support); --bench: per-call times
basalt_test(decode_cluster_parity gpu
            SOURCES tests/models/qwen4exp/kernels/decode_cluster_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)
# the two-pass QSA block scores vs the 3xTF32 prompt scorer (the same ids, scored-again blocks bitwise) and vs a
# CPU reference (GPU, synthetic, no model); --bench: per-call times
basalt_test(qsa_two_pass_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_two_pass_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

basalt_test(rope_parity gpu
            SOURCES tests/models/qwen4exp/kernels/rope_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)
# the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
basalt_test(route_window_parity gpu
            SOURCES tests/models/qwen4exp/kernels/route_window_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})

basalt_test(router_top10_parity gpu
            SOURCES tests/models/qwen4exp/kernels/router_top10_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

basalt_test(s_gemv_parity gpu
            SOURCES tests/models/qwen4exp/kernels/s_gemv_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)
basalt_test(s_gemv_q8k_parity gpu
            SOURCES tests/models/qwen4exp/kernels/s_gemv_q8k_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

basalt_test(qsa_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

# the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
# kernel's reach, with tied and with equal scores (synthetic, no model)
basalt_test(qsa_scores_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_scores_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20)
basalt_test(qsa_topk_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_topk_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)

# the PLE n-gram hash, the IQ4_NL table read, and the PLE block:
# `ngram.cpp` is host-only but lives in `kernels` because `ple.cu` shares its geometry constants, and
# splitting them across two libraries would only add a layer.
#
# The dense section (extracted to a file), the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
# artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
# INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
# re-learning.
add_executable(ple_parity tests/models/qwen4exp/kernels/ple_parity.cpp)
target_include_directories(ple_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_parity PRIVATE model_qwen4exp_kernels ${_gpu_runtime_target})
set(PLE_FIXTURE_DIR "" CACHE PATH "Directory containing the ple_in.bin and ple_out.bin parity fixtures")
if(PLE_FIXTURE_DIR)
basalt_gpu_test(NAME ple_parity COMMAND ple_parity --selftest
--in "${PLE_FIXTURE_DIR}/ple_in.bin" --out "${PLE_FIXTURE_DIR}/ple_out.bin"
WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
basalt_test(kv_q8_parity gpu
            SOURCES tests/models/qwen4exp/kernels/kv_q8_parity.cpp
            LIBS model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})

# Decode attention for a few queries vs qsa_decode_attn_batch + the gate, bitwise (GPU, synthetic, no model).
basalt_test(qsa_dec_attn_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20)
basalt_test(qsa_dec_fused_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_dec_fused_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20)
basalt_gpu_test(NAME qsa_dec_fused_q4_parity COMMAND qsa_dec_fused_parity 20 0 1)
basalt_gpu_test(NAME qsa_dec_fused_q4_split_parity COMMAND qsa_dec_fused_parity 20 1 1)
basalt_gpu_test(NAME qsa_dec_fused_fp4_parity COMMAND qsa_dec_fused_parity 20 0 1 1)
basalt_gpu_test(NAME qsa_dec_fused_fp4_split_parity COMMAND qsa_dec_fused_parity 20 1 1 1)
basalt_gpu_test(NAME qsa_dec_fused_fp16_parity COMMAND qsa_dec_fused_parity 20 0 0 0 1)
basalt_gpu_test(NAME qsa_dec_fused_fp16_split_parity COMMAND qsa_dec_fused_parity 20 1 0 0 1)
basalt_test(qsa_seg_parity gpu
            SOURCES tests/models/qwen4exp/kernels/qsa_seg_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20)
basalt_test(ple_win_parity gpu
            SOURCES tests/models/qwen4exp/kernels/ple_win_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20)
basalt_test(ple_key_rows_parity gpu
            SOURCES tests/models/qwen4exp/kernels/ple_key_rows_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20)
basalt_test(q5k_head_parity gpu
            SOURCES tests/models/qwen4exp/kernels/q5k_head_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20000 5)
basalt_test(q80_proxy_parity gpu
            SOURCES tests/models/qwen4exp/kernels/q80_proxy_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 100000 200)
basalt_test(q80_vhead_parity gpu
            SOURCES tests/models/qwen4exp/kernels/q80_vhead_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20000 3)
basalt_test(q6k_head_parity gpu
            SOURCES tests/models/qwen4exp/kernels/q6k_head_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 20000 5)
basalt_test(q6k_vhead_parity gpu
            SOURCES tests/models/qwen4exp/kernels/q6k_vhead_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS 65536 5)

# KV streaming: streamed vs resident attention, bitwise (GPU, synthetic, no model).
basalt_test(kv_stream_parity gpu
            SOURCES tests/models/qwen4exp/kernels/kv_stream_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})

# the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
basalt_test(kv_hybrid_parity gpu
            SOURCES tests/models/qwen4exp/kernels/kv_hybrid_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
# Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
basalt_test(kv_q4_parity gpu
            SOURCES tests/models/qwen4exp/kernels/kv_q4_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
# NVFP4 KV (E2M1 + E4M3/16) in the Q4_0 slots: the append, prompt batch, staging and gather against the CPU
# block reference (GPU, synthetic, no model).
basalt_test(kv_nvfp4_parity gpu
            SOURCES tests/models/qwen4exp/kernels/kv_nvfp4_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
# The fused decode attention on a q4_0 cache against int8: us per call and the GB/s over the bytes each reads.
basalt_test(q4_attn_bench gpu
            SOURCES tests/models/qwen4exp/kernels/q4_attn_bench.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
basalt_test(cvec_parity gpu
            SOURCES tests/models/qwen4exp/kernels/cvec_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})

# The per-hit and grouped expert kernels vs the reference ones, bitwise (GPU, synthetic, no model).
# `--bench` adds timings on engine-like shapes.
basalt_test(s2_expert_grouped_parity gpu
            SOURCES tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp
            LIBS model_qwen4exp_kernels ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories}
            ARGS --selftest)
# a prompt loan's table work: the re-lend split and the routed experts' trades, on a model of the cache (CPU only)
basalt_test(loan_moves_test cpu
            SOURCES tests/program/loan_moves_test.cpp src/models/qwen4exp/serve/loan_moves.cpp
            LIBS warnings
            INCLUDES include src/models/qwen4exp/serve
            TIMEOUT 60)
# the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
add_executable(ple_reader_test tests/ngram/ple_reader_test.cpp)
target_include_directories(ple_reader_test PRIVATE ${_gpu_include_directories})
target_link_libraries(ple_reader_test PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
basalt_gpu_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

# a token's dense prompt product at its full window width against the same rows in narrower and wider batches
basalt_test(prefill_width_qwen4exp_test gpu
            SOURCES tests/cuda/prefill_width_test.cpp
            LIBS model_qwen4exp_prefill ${_gpu_runtime_target}
            SKIP77
            TIMEOUT 300)
# the fused int8 experts against a double-precision reference and the MMQ path (exit 77 without int8 tensor cores)
basalt_test(prefill_fused_moe_test gpu
            SOURCES tests/models/qwen4exp/prefill/prefill_fused_moe_test.cpp
            LIBS model_qwen4exp_moe_fused ${_gpu_runtime_target}
            SKIP77
            TIMEOUT 300)
# the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
basalt_test(prefill_fused_iq_test gpu
            SOURCES tests/models/qwen4exp/prefill/prefill_fused_iq_test.cpp
            LIBS model_qwen4exp_moe_fused ${_gpu_runtime_target}
            SKIP77
            TIMEOUT 600)
add_executable(prefill_pinned_copy_test tests/models/qwen4exp/prefill/prefill_pinned_copy_test.cpp)
target_include_directories(prefill_pinned_copy_test PRIVATE src)
basalt_cpu_test(NAME prefill_pinned_copy_test COMMAND prefill_pinned_copy_test)
# the prompt path's routed-entry histogram against a host count
basalt_test(prefill_route_count_test gpu
            SOURCES tests/models/qwen4exp/prefill/prefill_route_count_test.cpp
            LIBS model_qwen4exp_prefill ${_gpu_runtime_target}
            SKIP77
            TIMEOUT 120)
# a layer-major prompt read's groups of chunks
basalt_test(layer_major_groups_test cpu
            SOURCES tests/models/qwen4exp/prefill/layer_major_groups_test.cpp
            LIBS model_qwen4exp_prefill ${_gpu_runtime_target})
# the prompt path's buffer layout against its sizing (no device memory), once per expert layout
add_executable(prefill_layout_test tests/models/qwen4exp/prefill/prefill_layout_test.cpp)
target_link_libraries(prefill_layout_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
foreach(_mode nvfp4 mixed kquant q2)
basalt_gpu_test(NAME prefill_layout_${_mode} COMMAND prefill_layout_test ${_mode})
set_tests_properties(prefill_layout_${_mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endforeach()
# MMQ for the K-quant experts against the FP16 dequant + cuBLAS path and a double-precision reference (--bench: timings)
basalt_test(prefill_mmq_iq1s_test gpu
            SOURCES tests/cuda/prefill_mmq_iq1s_test.cpp
            LIBS model_qwen4exp_prefill mmq kernels ${_gpu_runtime_target}
            SKIP77
            TIMEOUT 600)
basalt_test(prefill_mmq_kq_test gpu
            SOURCES tests/models/qwen4exp/prefill/prefill_mmq_kq_test.cpp
            LIBS model_qwen4exp_prefill mmq model_qwen4exp_kernels ${_gpu_runtime_target}
            SKIP77
            TIMEOUT 600)

# the hc up product fused with the mix against cuBLAS + gr_mix_r (bitwise) and a double-precision reference
basalt_test(prefill_hc_up_mix_test gpu
            SOURCES tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp
            LIBS model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target}
            ARGS --no-bench
            SKIP77
            TIMEOUT 300)
# the SwiGLU epilogue's branch-free SiLU quotient against the plain expression on every float (built as the product is)
add_executable(silu_parity tests/kernels/silu_parity.cu)
set_target_properties(silu_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(silu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(silu_parity PRIVATE ${_gpu_runtime_target})
basalt_gpu_test(NAME silu_parity COMMAND silu_parity)
set_tests_properties(silu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
basalt_test(prefill_fp4_test gpu
            SOURCES tests/models/qwen4exp/prefill/prefill_fp4_test.cpp
            LIBS prefill_fp4 mmq ${_gpu_runtime_target}
            ARGS --no-bench
            SKIP77
            TIMEOUT 300)

basalt_test(ds41_peer_parity gpu
            SOURCES tests/kernels/ds41_peer_parity.cpp
            LIBS model_qwen4exp_engine kernels kernels_cpu core ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
# DEC_MOE's kernels on real GGUF experts, bitwise vs the path they replace (--bench: timings)
add_executable(dec_moe_parity tests/models/qwen4exp/kernels/dec_moe_parity.cpp)
target_include_directories(dec_moe_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dec_moe_parity PRIVATE model_qwen4exp_kernels artifact ggml_quants ${_gpu_runtime_target})
basalt_gpu_test(NAME dec_moe_parity_nvfp4 COMMAND dec_moe_parity --nvfp4)   # synthetic experts: no GGUF needed
basalt_gpu_test(NAME dec_moe_parity_kq COMMAND dec_moe_parity --kq)   # synthetic K-quant and i-quant experts at the real geometry

add_executable(ple_q5_parity tests/kernels/ple_q5_parity.cpp)
target_link_libraries(ple_q5_parity PRIVATE model_qwen4exp_kernels kernels artifact ggml_quants ${_gpu_runtime_target})
# a synthetic BF16 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
# reader, every element against an independent field-by-field decode (host, synthetic, no model)
basalt_test(ple_bf16_parity cpu
            SOURCES tests/kernels/ple_bf16_parity.cpp
            LIBS model_qwen4exp_kernels kernels core ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
# a synthetic Q5_1 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
# reader, every element against an independent decode of the logical codes on the d/m grid (host, synthetic)
basalt_test(ple_q5_1_parity cpu
            SOURCES tests/kernels/ple_q5_1_parity.cpp
            LIBS model_qwen4exp_kernels kernels core ${_gpu_runtime_target}
            INCLUDES ${_gpu_include_directories})
