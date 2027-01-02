# The programs: basalt-next, basalt-bench, basalt-device, and their shared libraries.

# The commit stamp is refreshed on every build, by a target that rewrites the header only when the commit changed.
set(_git_stamp ${CMAKE_BINARY_DIR}/stamp/basalt_git.h)
add_custom_target(git_stamp
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake
  BYPRODUCTS ${_git_stamp}
  COMMENT "Refreshing the commit stamp")
execute_process(COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${_git_stamp}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_stamp.cmake)

# The engine driven as a child process and the report logic shared by basalt-next and basalt-bench.
add_library(engine_session STATIC src/program/engine_session.cpp src/program/load_summary.cpp src/program/auto_plan.cpp
            src/program/run_info.cpp src/program/host_rates.cpp src/program/gpu_select.cpp src/program/image_loan.cpp)
target_include_directories(engine_session PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(engine_session PUBLIC platform kernels_cpu Threads::Threads)

# The GBNF grammar engine and the JSON-schema and tool-call grammar builders (CPU only, no engine dependency).
add_library(grammar STATIC src/program/grammar/grammar.cpp src/program/grammar/schema.cpp src/program/grammar/json_schema.cpp
            src/program/grammar/schema_convert.cpp src/program/grammar/guard.cpp)
target_include_directories(grammar PUBLIC include)
target_link_libraries(grammar PRIVATE warnings)

# The C++ byte-level BPE tokenizer the engine runs on request text (CPU only).
add_library(tokenizer STATIC src/program/tokenizer/bpe.cpp
            src/program/tokenizer/unicode_flags.cpp src/program/tokenizer/pretok_qwen35.cpp
            src/program/tokenizer/pretok_cased.cpp)
target_include_directories(tokenizer PUBLIC include PRIVATE src/program/tokenizer)
target_link_libraries(tokenizer PRIVATE warnings)

# basalt-device: what the card is, and whether it works, without a model.
add_executable(basalt-device src/program/device_main.cpp)
target_link_libraries(basalt-device PRIVATE core)

# The standard benchmark: a host-only program that drives the engine over its stdin/stdout protocol.
add_executable(basalt-bench src/program/bench_main.cpp src/program/quality_suite.cpp)
basalt_ship_to_bin(basalt-bench)
add_subdirectory(tools/vision)
add_dependencies(basalt-bench basalt-next basalt-device git_stamp)
target_include_directories(basalt-bench PRIVATE ${CMAKE_BINARY_DIR}/stamp)
target_link_libraries(basalt-bench PRIVATE engine_session platform warnings ${CMAKE_DL_LIBS})
target_compile_definitions(basalt-bench PRIVATE
  BASALT_BENCH_ENGINE="$<TARGET_FILE:basalt-next>"
  BASALT_BENCH_DEVICE="$<TARGET_FILE:basalt-device>"
  BASALT_BENCH_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data/bench"
  BASALT_BENCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  BASALT_BENCH_BUILD_TYPE="$<CONFIG>"
  BASALT_BENCH_CUDA="${CMAKE_CUDA_COMPILER_VERSION}")
