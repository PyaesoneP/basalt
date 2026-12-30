# The layered engine (src/next): data/ is plain structs, calc/ pure functions over them, act/ the executors.
add_library(next_calc STATIC src/next/calc/expert_split.cpp src/next/calc/vram_tier.cpp)
target_include_directories(next_calc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(next_calc PRIVATE warnings)
add_library(next_act STATIC src/next/act/device.cpp src/next/act/bell.cpp src/next/act/blob_copier.cpp)
target_link_libraries(next_act PUBLIC next_calc core tiers ${_gpu_runtime_target} PRIVATE warnings)
