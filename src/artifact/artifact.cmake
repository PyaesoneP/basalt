# The GGUF reader (header-only) and its two small programs.

# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

add_executable(basalt-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(basalt-gguf PRIVATE artifact models)

add_executable(basalt-dequant src/artifact/dequant.cpp)
target_link_libraries(basalt-dequant PRIVATE artifact)
# this file is nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(basalt-dequant PRIVATE DEQUANT_SELFTEST)
