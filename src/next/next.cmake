# The layered engine (src/next): data/ is plain structs, calc/ pure functions over them, act/ the executors.
add_library(next_calc STATIC src/next/calc/expert_split.cpp src/next/calc/expert_counts.cpp src/next/calc/vram_tier.cpp src/next/calc/swaps.cpp src/next/calc/options.cpp
  src/next/calc/conversation.cpp src/next/calc/read_plan.cpp src/next/calc/ring.cpp src/next/calc/parking.cpp
  src/next/calc/vocabulary.cpp src/next/calc/request.cpp src/next/calc/prompt.cpp src/next/calc/reply.cpp
  src/next/calc/picture.cpp src/next/calc/report.cpp src/next/calc/turns.cpp)
target_include_directories(next_calc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(next_calc PUBLIC core PRIVATE vision_core warnings)
add_library(next_act STATIC src/next/act/device.cpp src/next/act/bell.cpp src/next/act/blob_copier.cpp src/next/act/generate.cpp
  src/next/act/cpu_experts.cpp src/next/act/expert_tiers.cpp src/next/act/expert_stream.cpp src/next/act/expert_start.cpp src/next/act/cache_room.cpp src/next/act/drafting.cpp src/next/act/draws.cpp
  src/next/act/serve.cpp src/next/act/jobs.cpp src/next/act/files.cpp src/next/act/pipe.cpp src/next/act/checkpoints.cpp src/next/act/texts.cpp src/next/act/ram.cpp src/next/act/window_log.cpp src/next/act/writer.cpp
  src/next/act/watchdog.cpp src/next/act/waiting_rows.cpp src/next/act/parking.cpp)
target_link_libraries(next_act PUBLIC next_calc vision_core core tiers grammar tokenizer spec ${_gpu_runtime_target} PRIVATE warnings)

# basalt-next: the program, over the models that have an entry (cmake/models.cmake)
add_executable(basalt-next src/next/act/main.cpp src/program/cli/serve.cpp)
basalt_ship_to_bin(basalt-next)
target_include_directories(basalt-next PRIVATE ${CMAKE_BINARY_DIR}/generated ${CMAKE_BINARY_DIR}/stamp)
add_dependencies(basalt-next git_stamp)
target_link_libraries(basalt-next PRIVATE next_act engine_session ${_gpu_runtime_target} warnings)
foreach(_m IN LISTS BASALT_MODELS)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/models/${_m}/next/act/entry.cpp)
    target_link_libraries(basalt-next PRIVATE ${_m}_act)
  endif()
endforeach()
