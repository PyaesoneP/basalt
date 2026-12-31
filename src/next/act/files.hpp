// src/next/act/files.hpp - whole files, as clients name them: a request's pictures, and where they go encoded.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::next {

/// Both refused with a Failure where the file does not open or does not take it all.
std::vector<uint8_t> read_file(const std::string& name);
void write_file(const std::string& name, const std::vector<uint8_t>& bytes);

}  // namespace basalt::next
