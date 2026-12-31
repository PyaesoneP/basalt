// src/next/calc/request.hpp - the server's lines read.
#pragma once

#include "next/data/request.hpp"

namespace basalt::next {

constexpr int kMostPenaltyRows = 4096;   ///< the tokens a request's penalties count at most

/// A GEN or GENI line. `more_samplers`: --more-samplers on.
Request read_request(const std::string& line, int vocab, bool more_samplers);
HeldPrompt read_held(const std::string& text);
/// Whether `line` is a command with text after it.
bool has_text(const std::string& line);
TextHeader read_text_header(const std::string& line);
/// The words of a line.
std::vector<std::string> words_of(const std::string& line);
/// VRAM [MIB]: the MiB to leave free, `at_start` without a number, -1 for another command.
int64_t read_reserve(const std::vector<std::string>& words, int64_t at_start);

}  // namespace basalt::next
