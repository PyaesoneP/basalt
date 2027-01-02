# The models a build contains. A model left out is not compiled or linked into basalt-next.

# Every model that ships: the architecture ids, as `general.architecture` names them.
# qwen4exp is the supported Qwen4 family entry; full FP8 qwen4moe packs are a known unsupported format.
set(BASALT_BUILTIN_MODELS qwen4exp mistral5)

# BASALT_MODELS is required, with no default: a configure that leaves it out stops and says how to set it. "all" follows
# BASALT_BUILTIN_MODELS, so a build folder picks up a model added later. The cache keeps the word, not the list.
set(BASALT_MODELS "" CACHE STRING
    "Models to build (required): all, or a semicolon list from: ${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" ", " _basalt_valid "${BASALT_BUILTIN_MODELS}")
if(NOT BASALT_MODELS)
  message(FATAL_ERROR "BASALT_MODELS is not set: pass -DBASALT_MODELS=all to build every model, or a semicolon list "
                      "from: ${_basalt_valid} (quote the list, as in \"-DBASALT_MODELS=qwen4exp\")")
endif()
if(BASALT_MODELS STREQUAL "all")
  set(BASALT_MODELS ${BASALT_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES BASALT_MODELS)
foreach(_m IN LISTS BASALT_MODELS)
  if(NOT _m IN_LIST BASALT_BUILTIN_MODELS)
    message(FATAL_ERROR "BASALT_MODELS names '${_m}', which is not a Basalt model. Valid: all, ${_basalt_valid}")
  endif()
endforeach()
message(STATUS "basalt: models ${BASALT_MODELS}")

# The layered engine (src/next/act/main.cpp), over the models it runs.
set(_basalt_registrations "")
foreach(_m IN LISTS BASALT_MODELS)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/models/${_m}/next/act/entry.cpp)
    string(APPEND _basalt_registrations "BASALT_BUILT_MODEL(${_m})\n")
  endif()
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/next_models.inc CONTENT "${_basalt_registrations}" @ONLY)
