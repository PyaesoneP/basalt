# Speculation components that need no GPU.

add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/draft_policy.cpp)
target_include_directories(spec PUBLIC include)
