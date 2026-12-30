// src/next/calc/options.hpp - the options of a start as one table: the command line and the help are read from it.
#pragma once

#include "next/data/options.hpp"

#include <string>
#include <variant>
#include <vector>

namespace basalt::next {

struct Option {
    const char* name;                     ///< "--max-new"
    std::variant<bool Options::*, int64_t Options::*, uint64_t Options::*, double Options::*, std::string Options::*> to;
    const char* value;                    ///< its value in the help, "a|b" for one of these words; "" for a switch
    const char* help;
    double least = 0, most = 1ull << 53;  ///< a number's range
    const char* arch = "";                ///< the one model that takes it
};

const std::vector<Option>& option_table();

/// `args` as the options of a start of model `arch` ("" when --model names none).
Options read_options(const std::vector<std::string>& args, const std::string& arch);
std::string option_help();
/// Token ids separated by commas or blanks.
std::vector<int32_t> read_ids(const std::string& text, std::string& error);

}  // namespace basalt::next
