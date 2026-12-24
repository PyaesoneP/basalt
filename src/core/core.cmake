# The GPU runtime and the storage and transfer tiers (VRAM slots, RAM and file source, peer card).

add_library(core STATIC src/core/device.cu src/core/pinned.cu src/core/region_copy.cu src/core/ram_load.cpp src/core/read_ahead.cpp src/core/vmm.cpp src/core/kv_arena.cpp src/core/graph.cpp src/core/weights.cpp src/core/loader.cpp
                             src/core/host_plan.cpp src/core/checkpoint_transfer.cpp src/core/staged_copy.cpp src/core/prompt_stage.cpp src/core/card_link.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
# cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
# linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
target_link_libraries(core PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

# the storage and transfer tier shared by the models (VRAM slots, RAM and file source, peer card)
add_library(tiers STATIC src/core/expert_source.cpp src/core/file_expert_source.cpp src/core/arena_expert_source.cpp src/core/expert_tier_plans.cpp src/core/expert_readers.cpp src/core/expert_file_map.cpp src/core/expert_read_plan.cpp src/core/expert_slots.cpp src/core/resident_copy.cpp src/core/resident_moves.cpp src/core/expert_cache.cpp src/core/peer_experts.cpp src/core/conversation_container.cpp src/core/conversation_store.cpp src/core/conversation_load.cpp src/core/conversation_memory.cpp)
target_include_directories(tiers PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tiers PUBLIC core kernels kernels_cpu ${_gpu_runtime_target})
