# The layered engine's tests (BUILD_TESTING), included from tests/tests.cmake.

# act/ calls calc/, both read data/; calc/ and data/ reach no device, thread, file, clock or log
add_test(NAME layers COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_layers.py)
set_property(TEST layers APPEND PROPERTY LABELS cpu)
# where a layer's routed experts run, against the rule written out plainly, and the staged count per miss count
basalt_test(expert_split_test cpu SOURCES tests/next/expert_split_test.cpp LIBS next_calc warnings)
# a program's steps and arguments, and a layout measured and handed out
basalt_test(program_test cpu SOURCES tests/next/program_test.cpp LIBS next_calc warnings)
