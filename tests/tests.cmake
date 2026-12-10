# The shared tests and parity programs (BUILD_TESTING). A model's own tests are in tests/models/<arch>/tests.cmake.

# the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
add_executable(gguf_reader_test tests/artifact/gguf_reader_test.cpp)
target_link_libraries(gguf_reader_test PRIVATE artifact)
basalt_cpu_test(NAME gguf_reader_test COMMAND gguf_reader_test)
# a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
target_include_directories(gguf_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
target_link_libraries(gguf_split_test PRIVATE artifact model)
basalt_cpu_test(NAME gguf_split_test COMMAND gguf_split_test)
# the adapter registry: lookup by architecture and the refusals of a file it cannot run (synthetic)
add_executable(adapter_registry_test tests/model/adapter_registry_test.cpp)
target_include_directories(adapter_registry_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
target_link_libraries(adapter_registry_test PRIVATE model)
basalt_cpu_test(NAME adapter_registry_test COMMAND adapter_registry_test)
# several sessions' windows as one window of segments (header-only, CPU)
add_executable(batch_window_test tests/model/batch_window_test.cpp)
target_include_directories(batch_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(batch_window_test PRIVATE warnings)
basalt_cpu_test(NAME batch_window_test COMMAND batch_window_test)
# the real adapters, through the program's registration (needs the CUDA runtime, not a GPU's work)
add_executable(adapter_builtin_test tests/model/adapter_builtin_test.cpp)
target_link_libraries(adapter_builtin_test PRIVATE models)
basalt_gpu_test(NAME adapter_builtin_test COMMAND adapter_builtin_test)
# the split of a layer's RAM experts between the cards (no GPU)
add_executable(peer_take_test tests/prefill/peer_take_test.cpp)
target_include_directories(peer_take_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_cpu_test(NAME peer_take_test COMMAND peer_take_test)
# the two-pass QSA scorer's bound and cut-off rule (no GPU)
add_executable(qsa_two_pass_test tests/models/qwen4exp/kernels/qsa_two_pass_test.cpp)
target_include_directories(qsa_two_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_cpu_test(NAME qsa_two_pass_test COMMAND qsa_two_pass_test)
# shared code must not include a model; models must not include each other
# a check of the tree's text, in bash and python3: Linux's run covers it for every platform
add_test(NAME model_layering COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_model_layering.sh)
set_property(TEST model_layering APPEND PROPERTY LABELS cpu)
# the logit_bias protocol key: what parses and what is refused (host only)
add_executable(logit_bias_test tests/core/logit_bias_test.cpp)
target_include_directories(logit_bias_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_cpu_test(NAME logit_bias_test COMMAND logit_bias_test)

if(BASALT_EXL3)
    # the vendored kernels against tools/exl3_ref.py's fixtures (python tools/exl3_ref.py fixtures tests/fixtures/exl3
    # writes their inputs); the GPU parity also prints an FNV hash a change to exl3.cu must not move
    add_executable(exl3_parity tests/exl3/exl3_parity.cu)
    target_include_directories(exl3_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(exl3_parity PRIVATE basalt_exl3)
    file(GLOB _basalt_exl3_fixtures ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/exl3/*.bin)
    basalt_gpu_test(NAME exl3_parity COMMAND exl3_parity ${_basalt_exl3_fixtures})
    set_tests_properties(exl3_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    add_executable(exl3_cpu_ref_test tests/exl3/exl3_cpu_ref_test.cpp)
    target_link_libraries(exl3_cpu_ref_test PRIVATE basalt_exl3_cpu)
    basalt_cpu_test(NAME exl3_cpu_ref COMMAND exl3_cpu_ref_test ${_basalt_exl3_fixtures})
    set_tests_properties(exl3_cpu_ref PROPERTIES TIMEOUT 300)
    # the pool's band-cut tasks on an EXL3 expert (row_unit 128): bitwise the serial rows, at every cut and width
    add_executable(exl3_pool_test tests/exl3/exl3_pool_test.cpp)
    target_link_libraries(exl3_pool_test PRIVATE kernels_cpu)
    basalt_cpu_test(NAME exl3_pool_test COMMAND exl3_pool_test)
    set_tests_properties(exl3_pool_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

add_executable(host_registration_test tests/core/host_registration_test.cpp)
target_link_libraries(host_registration_test PRIVATE tiers)
basalt_gpu_test(NAME host_registration_test COMMAND host_registration_test)
set_tests_properties(host_registration_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# the conversation cache: retention bookkeeping (header-only), the memory budget, the snapshot's validation (host
# only: CUDA is linked but never initialized) and its transfer-failure paths, and a snapshot round trip on a device
add_executable(conversation_cache_test tests/core/conversation_cache_test.cpp)
target_include_directories(conversation_cache_test PRIVATE include)
basalt_cpu_test(NAME conversation_cache_test COMMAND conversation_cache_test)
# the RAM copy's pack bound beside the adaptive swaps' free places (header-only sizing, no GPU, no file)
add_executable(resident_pack_room_test tests/core/resident_pack_room_test.cpp)
target_include_directories(resident_pack_room_test PRIVATE include)
basalt_cpu_test(NAME resident_pack_room_test COMMAND resident_pack_room_test)
# conversation_memory.cpp asks the platform layer for the free RAM, so the probe comes along; it needs the system
# allocator and the OS memory query, and nothing from the GPU runtime.
add_executable(conversation_memory_test tests/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
target_include_directories(conversation_memory_test PRIVATE include)
target_link_libraries(conversation_memory_test PRIVATE platform)
basalt_cpu_test(NAME conversation_memory_test COMMAND conversation_memory_test)
add_executable(checkpoint_transfer_test tests/core/checkpoint_transfer_test.cpp)
target_link_libraries(checkpoint_transfer_test PRIVATE core)
basalt_gpu_test(NAME checkpoint_transfer_test COMMAND checkpoint_transfer_test)
set_tests_properties(checkpoint_transfer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
add_executable(region_copy_test tests/core/region_copy_test.cpp)
target_link_libraries(region_copy_test PRIVATE core)
basalt_gpu_test(NAME region_copy_test COMMAND region_copy_test)
set_tests_properties(region_copy_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

string(REPLACE "." "\\." _version_regex "${PROJECT_VERSION}")
basalt_cpu_test(NAME version_flag_test COMMAND basalt --version)
set_tests_properties(version_flag_test PROPERTIES PASS_REGULAR_EXPRESSION "^v${_version_regex}\r?\n$")

# built from the tokenizer sources with the standard library range checks on, so an out-of-range index aborts the test
add_executable(tokenizer_test tests/program/tokenizer_test.cpp src/program/tokenizer/bpe.cpp
               src/program/tokenizer/pretok_qwen35.cpp
               src/program/tokenizer/unicode_flags.cpp)
target_include_directories(tokenizer_test PRIVATE include src src/program/tokenizer)
target_compile_definitions(tokenizer_test PRIVATE _GLIBCXX_ASSERTIONS)
target_link_libraries(tokenizer_test PRIVATE warnings)
add_executable(tokenizer_bench tests/program/tokenizer_bench.cpp)
target_link_libraries(tokenizer_bench PRIVATE tokenizer warnings)
basalt_cpu_test(NAME tokenizer_test COMMAND tokenizer_test)
set_tests_properties(tokenizer_test PROPERTIES TIMEOUT 60)

# the host half of the vision library needs no GPU: the decode guard is checked here
add_executable(vision_preprocess_test tests/vision/preprocess_limit_test.cpp)
target_link_libraries(vision_preprocess_test PRIVATE vision_core)
basalt_cpu_test(NAME vision_preprocess_test COMMAND vision_preprocess_test)
# the image grid and canvas against the reference processor's sizes and Pillow's pixels (host only)
add_executable(vision_resize_test tests/vision/preprocess_test.cpp)
target_link_libraries(vision_resize_test PRIVATE vision_core warnings)
basalt_cpu_test(NAME vision_resize_test COMMAND vision_resize_test)
# FFmpeg found at run time, or the reason it is not (any machine: CI has no FFmpeg)
add_executable(ffmpeg_load_test tests/vision/ffmpeg_load_test.cpp)
target_link_libraries(ffmpeg_load_test PRIVATE vision_core warnings)
basalt_cpu_test(NAME ffmpeg_load_test COMMAND ffmpeg_load_test)
# video sampling, canvas, timestamps and patches against the reference processor; the committed clip is decoded
# where this machine has FFmpeg
add_executable(video_test tests/vision/video_test.cpp)
target_link_libraries(video_test PRIVATE vision_core warnings)
basalt_cpu_test(NAME video_test COMMAND video_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/video/synth.mp4)
# a prompt's rotary positions with pictures and video groups against the reference's get_rope_index
add_executable(mrope_positions_test tests/vision/mrope_positions_test.cpp)
target_link_libraries(mrope_positions_test PRIVATE vision_core warnings)
basalt_cpu_test(NAME mrope_positions_test COMMAND mrope_positions_test)
# the hand-declared FFmpeg ABI against FFmpeg's own headers, where this machine has them (nothing is linked)
find_path(BASALT_FFMPEG_HEADERS libavformat/avformat.h)
if(BASALT_FFMPEG_HEADERS)
  add_executable(ffmpeg_abi_test tests/vision/ffmpeg_abi_test.cpp)
  target_include_directories(ffmpeg_abi_test PRIVATE include ${BASALT_FFMPEG_HEADERS})
  basalt_cpu_test(NAME ffmpeg_abi_test COMMAND ffmpeg_abi_test)
  set_tests_properties(ffmpeg_abi_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DBASALT_STDIN_STOP_MODEL=<pack>, with python3)
if(BASALT_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
basalt_gpu_test(NAME stdin_stop_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                        $<TARGET_FILE:basalt> ${BASALT_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/conv.ids
                        ${BASALT_STDIN_STOP_ARGS})
set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DBASALT_GRAMMAR_MODEL=<pack>, with python3)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
basalt_gpu_test(NAME grammar_engine_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                        $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_ARGS})
set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DBASALT_GRAMMAR_MODEL, with python3; -DBASALT_GRAMMAR_BATCH_ARGS=<server args>)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
basalt_gpu_test(NAME grammar_batch_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                        $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_BATCH_ARGS})
set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

# speculative multi-slot batch identity (`--serve --batch 2..64 --spec 8` vs `--batch 1`, cold + warm replay;
# configure with -DBASALT_BATCH_IDENTITY_MODEL=/path/to/model.basalt and optional -DBASALT_BATCH_IDENTITY_ARGS=...)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
basalt_gpu_test(NAME batch_spec_identity_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_spec_identity_test.py
                        $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
set_tests_properties(batch_spec_identity_test PROPERTIES TIMEOUT 1500)
endif()

# a batch slot stopped by its client holds what the client saw, so the conversation continues without a re-read (same model
# variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
basalt_gpu_test(NAME batch_stop_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_stop_test.py
                        $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
set_tests_properties(batch_stop_test PROPERTIES TIMEOUT 600)
endif()

# a pass that continues a reply takes no turn checkpoint inside it (same model variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
basalt_gpu_test(NAME reply_checkpoint_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_checkpoint_test.py
                        $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
set_tests_properties(reply_checkpoint_test PROPERTIES TIMEOUT 600)
endif()

# the route tail skip against a plain CPU rule: which entries it drops over random windows, tables and ranks at each MoE
# model's geometry (GPU, synthetic, no model; --bench times the window kernel)
add_executable(route_tail_skip_parity tests/kernels/route_tail_skip_parity.cpp)
target_include_directories(route_tail_skip_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(route_tail_skip_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME route_tail_skip_parity COMMAND route_tail_skip_parity)
set_tests_properties(route_tail_skip_parity PROPERTIES SKIP_RETURN_CODE 77)
add_executable(dense_window_bench tests/kernels/dense_window_bench.cpp)
target_link_libraries(dense_window_bench PRIVATE kernels mmq ${_gpu_runtime_target})
add_executable(gdn_seg_split_parity tests/kernels/gdn_seg_split_parity.cpp)
target_link_libraries(gdn_seg_split_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME gdn_seg_split_parity COMMAND gdn_seg_split_parity)
set_tests_properties(gdn_seg_split_parity PROPERTIES SKIP_RETURN_CODE 77)
# the FP8 and FP4 codes as bf16x2 (narrow_bf16.cuh): the direct cvt (CUDA 13.2+) and the f16 route, every input
add_executable(narrow_bf16_parity tests/kernels/narrow_bf16_parity.cu)
set_target_properties(narrow_bf16_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(narrow_bf16_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(narrow_bf16_parity PRIVATE ${_gpu_runtime_target})
basalt_gpu_test(NAME narrow_bf16_parity COMMAND narrow_bf16_parity)
set_tests_properties(narrow_bf16_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(iq_parity tests/kernels/iq_parity.cpp)
target_include_directories(iq_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_parity PRIVATE kernels ${_gpu_runtime_target})
# the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
# and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
# BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
# explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.

# the labels a run reports: the CPU, the pack's quant, the cards an engine computes on, JSON quoting
add_executable(run_info_test tests/program/run_info_test.cpp)
target_link_libraries(run_info_test PRIVATE engine_session platform warnings)
basalt_cpu_test(NAME run_info_test COMMAND run_info_test)
set_tests_properties(run_info_test PROPERTIES TIMEOUT 60)
if(Python3_Interpreter_FOUND)
# protocol lines written from several threads each arrive whole on stdout
add_executable(protocol_test tests/core/protocol_test.cpp)
target_include_directories(protocol_test PRIVATE include)
target_link_libraries(protocol_test PRIVATE warnings Threads::Threads)
basalt_cpu_test(NAME protocol_test
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/core/protocol_test.py
                        $<TARGET_FILE:protocol_test>)
set_tests_properties(protocol_test PROPERTIES TIMEOUT 60)
endif()

# the C++ tokenizer's ids against tools/tokenizer.py over a corpus
# (-DBASALT_TOKENIZER_DIR=<a pack's extracted tokenizer/ directory>, with python3 and the regex package)
if(BASALT_TOKENIZER_DIR AND Python3_Interpreter_FOUND)
basalt_cpu_test(NAME tokenizer_parity
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/tokenizer_parity.py
                        $<TARGET_FILE:tokenizer_test> ${BASALT_TOKENIZER_DIR} ${BASALT_TOKENIZER_BIG})
set_tests_properties(tokenizer_parity PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
# the generator needs an interpreter WITH numpy: probe the configured one, a .venv, and the
# system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
set(_iq_python "")
set(_iq_candidates "")
if(IQ_FIXTURE_PYTHON)
list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
else()
if(Python3_Interpreter_FOUND)
  list(APPEND _iq_candidates ${Python3_EXECUTABLE})
endif()
list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                            /usr/bin/python3
                            python3)
endif()
foreach(_cand IN LISTS _iq_candidates)
if(_cand STREQUAL "")
  continue()
endif()
execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
if(_iq_probe EQUAL 0)
  set(_iq_python "${_cand}")
  break()
endif()
endforeach()
if(NOT _iq_python STREQUAL "")
basalt_cpu_test(NAME iq_parity_fixtures
         COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                 --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
# exit 3: numpy or the vendored gguf-py is missing (a trimmed checkout) - a skip, not a failure
set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
basalt_gpu_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
# the converter's own tests (the checkpoint repack, the pack sections, the requantizers): plain unittest, host only
basalt_cpu_test(NAME convert_tests COMMAND ${_iq_python} -m unittest discover -s tools/convert -p "test_*.py"
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
set_tests_properties(convert_tests PROPERTIES TIMEOUT 300)
else()
message(STATUS "basalt tests: no python3 with numpy was found (the configured interpreter and .venv "
               "were probed) - the iq_parity fixtures and its test and the converter tests are not registered; "
               "they need python3 with numpy and gguf-py")
endif()
# native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
# bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
add_executable(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
target_include_directories(mmvq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(mmvq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
# the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
# (GPU, synthetic, no model; --bench adds timings)
add_executable(iq_multi_parity tests/kernels/iq_multi_parity.cpp)
target_include_directories(iq_multi_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(iq_multi_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME iq_multi_parity COMMAND iq_multi_parity)

add_executable(sampler_parity tests/kernels/sampler_parity.cpp)
target_include_directories(sampler_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(sampler_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME sampler_parity COMMAND sampler_parity --selftest)
basalt_gpu_test(NAME sampler_split_parity COMMAND sampler_parity --split)
basalt_gpu_test(NAME sampler_drawn_parity COMMAND sampler_parity --drawn)
# a pick's log probability and the row's likeliest tokens (row_logprobs) against a double CPU reference
add_executable(logprobs_parity tests/kernels/logprobs_parity.cpp)
target_include_directories(logprobs_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(logprobs_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME logprobs_parity COMMAND logprobs_parity)

add_executable(quantize_act_parity tests/kernels/quantize_act_parity.cpp)
target_include_directories(quantize_act_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(quantize_act_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

add_executable(elementwise_parity tests/kernels/elementwise_parity.cpp)
target_include_directories(elementwise_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(elementwise_parity PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

if(BUILD_TESTING)
add_executable(doorbell_abort_test tests/kernels/doorbell_abort_test.cu)
target_link_libraries(doorbell_abort_test PRIVATE kernels ${_gpu_runtime_target})
basalt_gpu_test(NAME doorbell_abort_test COMMAND doorbell_abort_test)
set_tests_properties(doorbell_abort_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

add_executable(dequant_f16_parity tests/kernels/dequant_f16_parity.cpp)
target_include_directories(dequant_f16_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(dequant_f16_parity PRIVATE kernels artifact ${_gpu_runtime_target})

# working-set lock of a host region (CPU only).
add_executable(platform_memory_test tests/platform/memory_test.cpp)
target_link_libraries(platform_memory_test PRIVATE core ${_gpu_runtime_target})
basalt_cpu_test(NAME platform_memory_test COMMAND platform_memory_test)

# A path carried as UTF-8 reaching the OS intact: the seam in both directions, and a path past 260 chars
# (longPathAware). The program also runs itself as a child with a non-ASCII name as one argument, which is how a
# pack path typed by a user arrives.
add_executable(path_utf8_test tests/platform/path_utf8_test.cpp)
target_link_libraries(path_utf8_test PRIVATE platform)
basalt_cpu_test(NAME path_utf8_test COMMAND path_utf8_test)
set_tests_properties(path_utf8_test PROPERTIES TIMEOUT 60)

# platform::MappedFile, file_size and pread_all on a scratch file (CPU only).
add_executable(mapped_file_test tests/platform/mapped_file_test.cpp)
target_link_libraries(mapped_file_test PRIVATE platform)
basalt_cpu_test(NAME mapped_file_test COMMAND mapped_file_test)
set_tests_properties(mapped_file_test PROPERTIES TIMEOUT 60)
add_executable(mapped_file_large_test tests/platform/mapped_file_large_test.cpp)
target_link_libraries(mapped_file_large_test PRIVATE platform)
basalt_cpu_test(NAME mapped_file_large_test COMMAND mapped_file_large_test)
set_tests_properties(mapped_file_large_test PROPERTIES TIMEOUT 60)

# the platform seams below the engine: thread placement and topology, the compiler helpers, large host regions, the
# piped child, the system questions, the dynamic loader and the file writes and directory calls (CPU only, both platforms).
foreach(_t cpu_test compiler_test region_test process_pipe_test system_test file_write_test)
add_executable(platform_${_t} tests/platform/${_t}.cpp)
target_link_libraries(platform_${_t} PRIVATE platform Threads::Threads)
target_include_directories(platform_${_t} PRIVATE include)
basalt_cpu_test(NAME platform_${_t} COMMAND platform_${_t})
set_tests_properties(platform_${_t} PROPERTIES TIMEOUT 120)
endforeach()

# the engine's load lines condensed for basalt-bench: lines, throttling, terminal mode (CPU only)
add_executable(load_summary_test tests/program/load_summary_test.cpp)
target_link_libraries(load_summary_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME load_summary_test COMMAND load_summary_test)
set_tests_properties(load_summary_test PROPERTIES TIMEOUT 60)

# the engine as a child process: an error line in a healthy start does not fail it, an exit before READY does (CPU only)
add_executable(engine_session_test tests/program/engine_session_test.cpp)
target_link_libraries(engine_session_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME engine_session_test COMMAND engine_session_test)
set_tests_properties(engine_session_test PROPERTIES TIMEOUT 60)

# the engine log helper: the line each level renders (CPU only)
add_executable(log_test tests/core/log_test.cpp)
target_include_directories(log_test PRIVATE include)
target_link_libraries(log_test PRIVATE warnings)
basalt_cpu_test(NAME log_test COMMAND log_test)
set_tests_properties(log_test PROPERTIES TIMEOUT 60)
# the expert tiers' admission and placement rules on synthetic id streams (no GPU)
add_executable(tier_policy_test tests/core/tier_policy_test.cpp)
target_include_directories(tier_policy_test PRIVATE include)
basalt_cpu_test(NAME tier_policy_test COMMAND tier_policy_test)
# the prompt stager's unbuffered descriptor cache: identity, demotion and safe retirement (CPU only)
add_executable(prefill_stager_direct_test tests/prefill/stager_direct_test.cpp)
target_include_directories(prefill_stager_direct_test PRIVATE src include)
target_link_libraries(prefill_stager_direct_test PRIVATE platform ${_gpu_runtime_target})
basalt_cpu_test(NAME prefill_stager_direct_test COMMAND prefill_stager_direct_test)
set_tests_properties(prefill_stager_direct_test PROPERTIES TIMEOUT 60)
# the shared expert tier on a synthetic pack: slots follow a routing stream with an admission threshold (needs a GPU)
add_executable(exact_slots_test tests/core/exact_slots_test.cpp)
target_include_directories(exact_slots_test PRIVATE include)
target_link_libraries(exact_slots_test PRIVATE warnings)
basalt_cpu_test(NAME exact_slots_test COMMAND exact_slots_test)
set_tests_properties(exact_slots_test PROPERTIES TIMEOUT 60)

# basalt-probe's report: rates block and layout (CPU only)
add_executable(probe_report_test tests/program/probe_report_test.cpp)
target_link_libraries(probe_report_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME probe_report_test COMMAND probe_report_test)
set_tests_properties(probe_report_test PROPERTIES TIMEOUT 60)

# the gpu setting: parsing, the card choice and the roles, over fake card tables (CPU only)
add_executable(gpu_select_test tests/program/gpu_select_test.cpp)
target_link_libraries(gpu_select_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME gpu_select_test COMMAND gpu_select_test)
set_tests_properties(gpu_select_test PROPERTIES TIMEOUT 60)
add_executable(ppl_gate_test tests/program/ppl_gate_test.cpp)
target_link_libraries(ppl_gate_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME ppl_gate_test COMMAND ppl_gate_test)
set_tests_properties(ppl_gate_test PROPERTIES TIMEOUT 60)

# quality suite safetensors reader, Basalt row parser, KLD / top-1 / PPL / bootstrap math (CPU only)
add_executable(quality_suite_test tests/program/quality_suite_test.cpp src/program/quality_suite.cpp)
target_include_directories(quality_suite_test PRIVATE src/program include)
target_link_libraries(quality_suite_test PRIVATE platform warnings)
basalt_cpu_test(NAME quality_suite_test COMMAND quality_suite_test)
set_tests_properties(quality_suite_test PROPERTIES TIMEOUT 60)
add_executable(multi_gpu_test tests/model/multi_gpu_test.cpp src/model/multi_gpu.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_include_directories(multi_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(multi_gpu_test PRIVATE warnings)
basalt_cpu_test(NAME multi_gpu_test COMMAND multi_gpu_test)
set_tests_properties(multi_gpu_test PROPERTIES TIMEOUT 60)

add_executable(stage_tuner_test tests/model/stage_tuner_test.cpp src/model/stage_tuner.cpp)
target_include_directories(stage_tuner_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(stage_tuner_test PRIVATE warnings)
basalt_cpu_test(NAME stage_tuner_test COMMAND stage_tuner_test)
set_tests_properties(stage_tuner_test PROPERTIES TIMEOUT 60)
add_executable(chunk_plan_test tests/prefill/chunk_plan_test.cpp)
target_include_directories(chunk_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(chunk_plan_test PRIVATE warnings)
basalt_cpu_test(NAME chunk_plan_test COMMAND chunk_plan_test)
set_tests_properties(chunk_plan_test PROPERTIES TIMEOUT 60)

# basalt-probe's suggested values: the worker pick, the balance share and the suggestion lines (CPU only)
add_executable(probe_derive_test tests/program/probe_derive_test.cpp)
target_link_libraries(probe_derive_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME probe_derive_test COMMAND probe_derive_test)
set_tests_properties(probe_derive_test PROPERTIES TIMEOUT 60)

# the start-up picks for settings left out: the rules and the printed line (CPU only)
add_executable(image_loan_test tests/program/image_loan_test.cpp)
target_link_libraries(image_loan_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME image_loan_test COMMAND image_loan_test)
set_tests_properties(image_loan_test PROPERTIES TIMEOUT 60)
# the rows a verify window keeps when it ends the reply or not (CPU only)
add_executable(reply_rows_test tests/program/reply_rows_test.cpp)
target_include_directories(reply_rows_test PRIVATE src/program/serve)
target_link_libraries(reply_rows_test PRIVATE warnings)
basalt_cpu_test(NAME reply_rows_test COMMAND reply_rows_test)
set_tests_properties(reply_rows_test PROPERTIES TIMEOUT 60)
# the console's per-slot counts and the expert map's sample (CPU only)
add_executable(console_stats_test tests/program/console_stats_test.cpp)
target_include_directories(console_stats_test PRIVATE src/program/serve include)
target_link_libraries(console_stats_test PRIVATE warnings)
basalt_cpu_test(NAME console_stats_test COMMAND console_stats_test)
set_tests_properties(console_stats_test PROPERTIES TIMEOUT 60)
# a sent pick's log probability and the row's likeliest tokens (CPU only)
add_executable(logprobs_test tests/program/logprobs_test.cpp)
target_include_directories(logprobs_test PRIVATE src/program/serve include)
target_link_libraries(logprobs_test PRIVATE warnings)
basalt_cpu_test(NAME logprobs_test COMMAND logprobs_test)
set_tests_properties(logprobs_test PROPERTIES TIMEOUT 60)
# the lines the server reads from the engine: the conversation cache's figures and the context-overflow ERR
add_executable(protocol_lines_test tests/program/protocol_lines_test.cpp)
target_include_directories(protocol_lines_test PRIVATE include)
target_link_libraries(protocol_lines_test PRIVATE warnings)
basalt_cpu_test(NAME protocol_lines_test COMMAND protocol_lines_test)
set_tests_properties(protocol_lines_test PROPERTIES TIMEOUT 60)
add_executable(auto_plan_test tests/program/auto_plan_test.cpp)
target_link_libraries(auto_plan_test PRIVATE engine_session warnings)
basalt_cpu_test(NAME auto_plan_test COMMAND auto_plan_test)
set_tests_properties(auto_plan_test PROPERTIES TIMEOUT 60)

# the grammar engine: parse, accept/reject, UTF-8 across tokens, clone, lazy triggers and the vocabulary mask (CPU only)
add_executable(grammar_test tests/program/grammar_test.cpp)
target_link_libraries(grammar_test PRIVATE grammar warnings)
basalt_cpu_test(NAME grammar_test COMMAND grammar_test)
set_tests_properties(grammar_test PROPERTIES TIMEOUT 120)

# the pack vocabulary reader and the per-request window check (CPU only)
add_executable(grammar_guard_test tests/program/grammar_guard_test.cpp)
target_link_libraries(grammar_guard_test PRIVATE grammar warnings)
basalt_cpu_test(NAME grammar_guard_test COMMAND grammar_guard_test)
set_tests_properties(grammar_guard_test PROPERTIES TIMEOUT 120)

# schema-to-grammar and the tool-call grammar (CPU only)
add_executable(grammar_schema_test tests/program/grammar_schema_test.cpp)
target_link_libraries(grammar_schema_test PRIVATE grammar warnings)
basalt_cpu_test(NAME grammar_schema_test COMMAND grammar_schema_test)
set_tests_properties(grammar_schema_test PROPERTIES TIMEOUT 120)

# llama.cpp's own grammar tests (parser, accept/reject, state, schema-to-grammar) run against the grammar library (CPU only)
foreach(_t grammar_llama_parser_test grammar_llama_state_test grammar_llama_accept_test grammar_llama_schema_test)
add_executable(${_t} tests/program/${_t}.cpp)
target_link_libraries(${_t} PRIVATE grammar warnings)
basalt_cpu_test(NAME ${_t} COMMAND ${_t})
set_tests_properties(${_t} PROPERTIES TIMEOUT 300)
endforeach()
target_include_directories(grammar_llama_schema_test PRIVATE src/program/grammar)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
add_executable(pinned_shared_test tests/core/pinned_shared_test.cpp)
target_link_libraries(pinned_shared_test PRIVATE core ${_gpu_runtime_target})
basalt_cpu_test(NAME pinned_shared_test COMMAND pinned_shared_test)
endif()

add_executable(loader_test tests/core/loader_test.cpp)
target_link_libraries(loader_test PRIVATE core ${_gpu_runtime_target})
basalt_cpu_test(NAME loader_test COMMAND loader_test)
add_executable(load_progress_test tests/core/load_progress_test.cpp)
target_link_libraries(load_progress_test PRIVATE platform warnings)
target_include_directories(load_progress_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_cpu_test(NAME load_progress_test COMMAND load_progress_test)
add_executable(load_progress_two_starts_test tests/core/load_progress_two_starts_test.cpp)
target_link_libraries(load_progress_two_starts_test PRIVATE platform warnings)
target_include_directories(load_progress_two_starts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_cpu_test(NAME load_progress_two_starts_test COMMAND load_progress_two_starts_test)
add_executable(device_memory_test tests/core/device_memory_test.cpp)
target_link_libraries(device_memory_test PRIVATE core ${_gpu_runtime_target})
basalt_gpu_test(NAME device_memory_test COMMAND device_memory_test)
set_tests_properties(device_memory_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
add_executable(shipped_profiles_test tests/core/shipped_profiles_test.cpp)
target_link_libraries(shipped_profiles_test PRIVATE platform)
target_include_directories(shipped_profiles_test PRIVATE include)
basalt_cpu_test(NAME shipped_profiles_test COMMAND shipped_profiles_test)

add_executable(ple_reader_ram_test tests/ngram/ple_reader_ram_test.cpp src/ngram/ple_reader.cpp)
target_link_libraries(ple_reader_ram_test PRIVATE platform warnings Threads::Threads)
target_include_directories(ple_reader_ram_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
basalt_cpu_test(NAME ple_reader_ram_test COMMAND ple_reader_ram_test)
set_tests_properties(ple_reader_ram_test PROPERTIES TIMEOUT 60)

# The GPU test runs ON THE TARGET PC. `--selftest` allocates
# and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
# which is correct: an engine that targets one GPU should not report a pass for having no GPU.
basalt_gpu_test(NAME cuda_device_selftest COMMAND basalt-device --selftest)

add_executable(suffix_drafter_test tests/spec/suffix_drafter_test.cpp)
target_link_libraries(suffix_drafter_test PRIVATE spec)
basalt_cpu_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
add_executable(draft_policy_test tests/spec/draft_policy_test.cpp)
target_link_libraries(draft_policy_test PRIVATE spec)
basalt_cpu_test(NAME draft_policy_test COMMAND draft_policy_test)

# the serve loop's conversation-cache retention policy (header-only, no library to link)
add_executable(conv_cache_test tests/program/conv_cache_test.cpp)
target_include_directories(conv_cache_test PRIVATE include)
basalt_cpu_test(NAME conv_cache_test COMMAND conv_cache_test)
# a held conversation met against a prompt, the model's own pieces standing for the same bytes (header-only, CPU)
add_executable(prefix_anchor_test tests/program/prefix_anchor_test.cpp)
target_include_directories(prefix_anchor_test PRIVATE src)
target_link_libraries(prefix_anchor_test PRIVATE warnings)
basalt_cpu_test(NAME prefix_anchor_test COMMAND prefix_anchor_test)
# where a prompt read from token 0 places the chain's root: the system prompt's end, never the reply's header (CPU)
add_executable(prompt_parts_test tests/program/prompt_parts_test.cpp)
target_include_directories(prompt_parts_test PRIVATE src)
target_link_libraries(prompt_parts_test PRIVATE warnings)
basalt_cpu_test(NAME prompt_parts_test COMMAND prompt_parts_test)
# a round's windows over a batch's rows: each slot's share and the first-fit groups (header-only, CPU)
add_executable(batch_plan_test tests/program/batch_plan_test.cpp)
target_include_directories(batch_plan_test PRIVATE src include)
target_link_libraries(batch_plan_test PRIVATE warnings)
basalt_cpu_test(NAME batch_plan_test COMMAND batch_plan_test)
# the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
add_executable(bf16_bits_test tests/kernels/bf16_bits_test.cpp)
target_include_directories(bf16_bits_test PRIVATE include)
basalt_cpu_test(NAME bf16_bits_test COMMAND bf16_bits_test)
# the tail skip's rule (rank, residency, drop) against hand-made and random windows (header-only, CPU)
add_executable(route_lossy_test tests/kernels/route_lossy_test.cpp)
target_include_directories(route_lossy_test PRIVATE include)
basalt_cpu_test(NAME route_lossy_test COMMAND route_lossy_test)

# the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
add_executable(router_dot_parity tests/kernels/cpu/router_dot_parity.cpp)
target_link_libraries(router_dot_parity PRIVATE kernels_cpu)
basalt_gpu_test(NAME router_dot_parity COMMAND router_dot_parity)

# a small chunk's experts on the CPU pool against MMQ and a double-precision reference
add_executable(prefill_cpu_share_test tests/cuda/prefill_cpu_share_test.cpp)
target_link_libraries(prefill_cpu_share_test PRIVATE mmq kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME prefill_cpu_share_test COMMAND prefill_cpu_share_test)
set_tests_properties(prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
# a second card's share of a chunk's experts against the main card's MMQ and a double-precision reference (two GPUs)
add_executable(peer_share_parity tests/prefill/peer_share_parity.cu)
target_link_libraries(peer_share_parity PRIVATE peer_share core ggml_quants ${_gpu_runtime_target})
basalt_gpu_test(NAME peer_share_parity COMMAND peer_share_parity)
set_tests_properties(peer_share_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# NVFP4 experts through MMQ (tile loader, per-16-scale dot, scale tail in SwiGLU) against CPU references, with a
# microbench line
add_executable(prefill_mmq_nvfp4_test tests/cuda/prefill_mmq_nvfp4_test.cpp)
target_link_libraries(prefill_mmq_nvfp4_test PRIVATE mmq ${_gpu_runtime_target})
basalt_gpu_test(NAME prefill_mmq_nvfp4_test COMMAND prefill_mmq_nvfp4_test --no-bench)
set_tests_properties(prefill_mmq_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
add_executable(prefill_mmq_mxfp4_test tests/cuda/prefill_mmq_mxfp4_test.cpp)
target_link_libraries(prefill_mmq_mxfp4_test PRIVATE mmq ${_gpu_runtime_target})
basalt_gpu_test(NAME prefill_mmq_mxfp4_test COMMAND prefill_mmq_mxfp4_test --no-bench)
set_tests_properties(prefill_mmq_mxfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer; with an experts.bin,
# a real NVFP4 expert's blocks and scale tail
add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
basalt_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)

add_executable(native_expert_parity tests/kernels/native_expert_parity.cpp)
target_include_directories(native_expert_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(native_expert_parity PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
# the FP8 block-128 kernels (the A3B pack's experts) against a double-precision reference, at both shapes
add_executable(fp8block_parity tests/kernels/fp8block_parity.cu)
target_link_libraries(fp8block_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME fp8block_parity COMMAND fp8block_parity)
add_executable(fp8moe_parity tests/kernels/fp8moe_parity.cu)
target_link_libraries(fp8moe_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME fp8moe_parity COMMAND fp8moe_parity)
add_executable(native_expert_bench tests/kernels/native_expert_bench.cpp)
target_include_directories(native_expert_bench PRIVATE ${_gpu_include_directories})
target_link_libraries(native_expert_bench PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
# IQ1_S and the limited-SwiGLU expert pairs at the DeepSeek geometry, GPU and CPU tiers against a double reference
add_executable(iq1s_parity tests/kernels/iq1s_parity.cpp)
target_include_directories(iq1s_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(iq1s_parity PRIVATE BASALT_IQ1S_GPU)
target_link_libraries(iq1s_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
basalt_gpu_test(NAME iq1s_parity COMMAND iq1s_parity)
set_tests_properties(iq1s_parity PROPERTIES TIMEOUT 300)
basalt_cpu_test(NAME iq1s_parity_cpu COMMAND iq1s_parity --cpu)
# native expert pairs on synthetic ggml-quantized weights at 2560/640: GPU and CPU experts against the float
# reference, GPU dequantizers against to_float.
foreach(_pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q6_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q2_K/q8_0 q3_K/q8_0)
  string(REPLACE "/" "_" _name "${_pair}")
  basalt_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
  set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
endforeach()
foreach(_pair q6_K/q8_0 q2_K/q8_0 q3_K/q8_0)
  string(REPLACE "/" "_" _name "${_pair}")
  basalt_cpu_test(NAME native_expert_parity_cpu_${_name} COMMAND native_expert_parity --cpu-synthetic ${_pair})
endforeach()
basalt_gpu_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
# Gemma 4's GELU experts, NVFP4 and MXFP8 (the padded down), CPU tier and GPU against a double reference
basalt_gpu_test(NAME native_expert_parity_gemma4 COMMAND native_expert_parity --gemma4)
# the AVX-512 Q8_K activation quantizer bit for bit against ggml's reference
basalt_cpu_test(NAME native_expert_parity_q8k_quant COMMAND native_expert_parity --q8k-quant)
# MXFP4 down experts at the deepseek41 geometry: dequantizer, the AVX-2/AVX-512 dots and one native expert
basalt_cpu_test(NAME native_expert_parity_mxfp4 COMMAND native_expert_parity --mxfp4)
# the BF16 token embedding gathered and dequantized bit for bit
basalt_gpu_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
# the Q6_K token embedding dequantized against ggml's reference
basalt_gpu_test(NAME native_expert_parity_q6k_embd COMMAND native_expert_parity --q6k-embd)
# the Q8_0 token embedding with its hot rows in VRAM, bit for bit against the mapped-only gather and ggml's reference
basalt_gpu_test(NAME native_expert_parity_q8_embd_hot COMMAND native_expert_parity --q8-embd-hot)
# NVFP4 on the CPU tier: AVX2/AVX-512 dots vs plain C, the expert with its tail scales vs a double reference
basalt_gpu_test(NAME native_expert_parity_nvfp4 COMMAND native_expert_parity --synthetic nvfp4/nvfp4 nvfp4/nvfp4)
set_tests_properties(native_expert_parity_nvfp4 PROPERTIES TIMEOUT 120)

# real-weight checks: test programs, not part of a release
add_executable(q5_projection_parity tests/kernels/q5_projection_parity.cpp)
target_include_directories(q5_projection_parity PRIVATE ${_gpu_include_directories})
target_link_libraries(q5_projection_parity PRIVATE kernels artifact ggml_quants ${_gpu_runtime_target})

# the cgroup quota files and the Linux affinity backend's headers
add_executable(cpu_quota_test tests/kernels/cpu/cpu_quota_test.cpp)
target_link_libraries(cpu_quota_test PRIVATE kernels_cpu)
basalt_cpu_test(NAME cpu_quota_test COMMAND cpu_quota_test)
add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
target_include_directories(pool_affinity_test PRIVATE src/platform)
target_link_libraries(pool_affinity_test PRIVATE kernels_cpu)
basalt_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
# one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
# the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
# the full model; run it by hand)
add_executable(dequant_bf16_test tests/kernels/dequant_bf16_test.cpp)
target_link_libraries(dequant_bf16_test PRIVATE kernels artifact ${_gpu_runtime_target})

# the CPU expert kernels on each instruction set side by side (timing; the parity checks are native_expert_parity)
add_executable(avx_bench tests/kernels/cpu/avx_bench.cpp)
target_link_libraries(avx_bench PRIVATE kernels_cpu)

# needs the AVX-512 VNNI and VBMI instruction sets, which not every host has

add_executable(nvfp4_cpu_rows_test tests/kernels/cpu/nvfp4_cpu_rows_test.cpp)
target_link_libraries(nvfp4_cpu_rows_test PRIVATE kernels_cpu)
basalt_cpu_test(NAME nvfp4_cpu_rows_test COMMAND nvfp4_cpu_rows_test)
set_tests_properties(nvfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

# the MXFP8 CPU dot on each instruction set, bit for bit against the scalar row (the AVX-512 rows run where the host has them)
add_executable(mxfp8_cpu_rows_test tests/kernels/cpu/mxfp8_cpu_rows_test.cpp)
target_link_libraries(mxfp8_cpu_rows_test PRIVATE kernels_cpu)
basalt_cpu_test(NAME mxfp8_cpu_rows_test COMMAND mxfp8_cpu_rows_test)
set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

# Both tests run on a synthetic expert fixture by default; --file experts.bin (the pack's experts section) checks real blobs.

# tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
add_executable(pool_stress tests/kernels/cpu/pool_stress.cpp)
target_link_libraries(pool_stress PRIVATE kernels_cpu)
basalt_cpu_test(NAME pool_stress COMMAND pool_stress 20)
# the multi-token native path against a serial reference, bitwise, at several worker counts
add_executable(pool_native_test tests/kernels/cpu/pool_native_test.cpp)
target_link_libraries(pool_native_test PRIVATE kernels_cpu platform)
basalt_cpu_test(NAME pool_native_test COMMAND pool_native_test)
# the AVX2 i-quant rows: the madd build against the AVX-VNNI build (bitwise) and a double reference
add_executable(iq_avx2_test tests/kernels/cpu/iq_avx2_test.cpp)
target_link_libraries(iq_avx2_test PRIVATE kernels_cpu platform)
basalt_cpu_test(NAME iq_avx2_test COMMAND iq_avx2_test)
# the AVX-512 i-quant rows: frozen output hashes, token-count independence and a double reference
add_executable(iq_avx512_test tests/kernels/cpu/iq_avx512_test.cpp)
target_link_libraries(iq_avx512_test PRIVATE kernels_cpu platform)
basalt_cpu_test(NAME iq_avx512_test COMMAND iq_avx512_test)
set_property(TEST iq_avx512_test APPEND PROPERTY LABELS avx512)

# DirectFile's io_uring backend
add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(direct_file_async_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
basalt_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)

foreach(_m IN LISTS BASALT_MODELS)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/${_m}/tests.cmake)
    include(tests/models/${_m}/tests.cmake)
  endif()
endforeach()
