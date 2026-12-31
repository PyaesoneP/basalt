// src/models/mistral5/next/calc/settings.hpp - the flags checked against the pack.
#pragma once

#include "models/mistral5/next/data/settings.hpp"
#include "next/data/options.hpp"

namespace basalt::mistral5 {

/// The options only this model takes.
std::vector<next::Option> own_options();

Settings read_flags(const Flags& f, const Spec& s);

}  // namespace basalt::mistral5
