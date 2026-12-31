// src/next/calc/options.hpp - the options of a start as one table: the command line and the help are read from it.
#pragma once

#include "next/data/options.hpp"
#include "next/data/traits.hpp"

#include <string>
#include <vector>

namespace basalt::next {

/// The options every model takes; the others are a model's own (ModelTraits::options).
const std::vector<Option>& shared_options();

/// `args` as the options of a start of a model with the options `own`.
Options read_options(const std::vector<std::string>& args, const std::vector<Option>& own);
/// Those of them that are on and change what the model says.
std::vector<const Option*> lossy_options(const Options& o, const std::vector<Option>& own);
/// The rows of a window (0: a token at a time), `drafts`: with the pack's own drafter.
int window_rows(const Options& o, const ModelTraits& m, bool drafts);
/// The help: the shared options, then each model's own.
std::string option_help(const std::vector<ModelTraits>& models);
/// Token ids separated by commas or blanks.
std::vector<int32_t> read_ids(const std::string& text, std::string& error);

}  // namespace basalt::next
