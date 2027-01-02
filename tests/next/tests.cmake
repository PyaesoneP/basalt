# The layered engine's tests (BUILD_TESTING), included from tests/tests.cmake.

# act/ calls calc/, both read data/; calc/ and data/ reach no device, thread, file, clock or log
add_test(NAME layers COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_layers.py)
set_property(TEST layers APPEND PROPERTY LABELS cpu)
# where a layer's routed experts run, against the rule written out plainly, and the staged count per miss count
basalt_test(expert_split_test cpu SOURCES tests/next/expert_split_test.cpp LIBS next_calc warnings)
# a program's steps and arguments, and a layout measured and handed out
basalt_test(program_test cpu SOURCES tests/next/program_test.cpp LIBS next_calc warnings)
# the VRAM tier's changes against a plain model of slots
basalt_test(vram_tier_test cpu SOURCES tests/next/vram_tier_test.cpp LIBS next_calc warnings)
# a prompt cut into groups of chunks, and the ring its experts pass through
basalt_test(read_plan_test cpu SOURCES tests/next/read_plan_test.cpp LIBS next_calc warnings)
basalt_test(options_test cpu SOURCES tests/next/options_test.cpp LIBS next_calc core warnings)
# the server's decisions: request lines, what of a prompt is held and read, a reply window by window, pictures, its lines
basalt_test(serving_test cpu SOURCES tests/next/serving_test.cpp LIBS next_calc grammar warnings)
# calculations shared with the old serving area, now owned by next
basalt_test(shared_calculations_test cpu SOURCES tests/next/shared_calculations_test.cpp LIBS next_calc warnings)
# a conversation parked in RAM and on disk and put back, its caches a model of a card's
basalt_test(parking_test gpu SOURCES tests/next/parking_test.cpp LIBS next_act warnings)
