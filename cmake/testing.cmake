# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.

function(_basalt_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(basalt_cpu_test)
  _basalt_labelled_test(cpu ${ARGN})
endfunction()
function(basalt_gpu_test)
  _basalt_labelled_test(gpu ${ARGN})
endfunction()

# One test program and its test, in one call:
#   basalt_test(<name> cpu|gpu SOURCES <src>... [LIBS <lib>...] [INCLUDES <dir>...] [ARGS <arg>...]
#               [SKIP77] [TIMEOUT <seconds>])
# builds <name> from SOURCES, links LIBS, and registers the test <name> running it with ARGS. SKIP77: exit code 77
# means skipped (no device, no fixture). A test with another shape is written out with the calls above.
function(basalt_test name label)
  cmake_parse_arguments(_t "SKIP77" "TIMEOUT" "SOURCES;LIBS;INCLUDES;ARGS" ${ARGN})
  add_executable(${name} ${_t_SOURCES})
  if(_t_INCLUDES)
    target_include_directories(${name} PRIVATE ${_t_INCLUDES})
  endif()
  target_link_libraries(${name} PRIVATE ${_t_LIBS})
  _basalt_labelled_test(${label} NAME ${name} COMMAND ${name} ${_t_ARGS})
  set(_props "")
  if(_t_SKIP77)
    list(APPEND _props SKIP_RETURN_CODE 77)
  endif()
  if(_t_TIMEOUT)
    list(APPEND _props TIMEOUT ${_t_TIMEOUT})
  endif()
  if(_props)
    set_tests_properties(${name} PROPERTIES ${_props})
  endif()
endfunction()
