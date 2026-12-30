// src/models/mistral5/next/calc/settings.hpp - the flags checked against the pack.
#pragma once

#include "models/mistral5/next/data/settings.hpp"

namespace basalt::mistral5 {

Settings read_flags(const Flags& f, const Spec& s);

}  // namespace basalt::mistral5
