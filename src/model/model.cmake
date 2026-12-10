# The adapter interface and registry, the composition root that registers the built models, and the plan headers.

# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/rope_flags.cpp src/model/route_flags.cpp src/model/batch_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE BASALT_KNOWN_MODELS="${_basalt_known}" BASALT_BUILT_MODELS="${_basalt_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC artifact warnings)

# The composition root links the built models and sees their ids (BASALT_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
foreach(_m IN LISTS BASALT_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC BASALT_MODEL_${_up}=1)
endforeach()

# Also header-only: the planner holds no state, so its decision is arithmetic you can check by hand.
add_library(plan INTERFACE)
target_include_directories(plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(plan INTERFACE warnings)
