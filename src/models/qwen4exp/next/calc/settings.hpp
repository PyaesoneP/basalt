// src/models/qwen4exp/next/calc/settings.hpp - the flags checked against the pack.
#pragma once

#include "models/qwen4exp/next/data/settings.hpp"
#include "next/data/options.hpp"

#include <string_view>

namespace basalt::qwen4exp {

/// The options only this family takes.
std::vector<next::Option> own_options();

Settings read_flags(const Flags& f, const Spec& s);

/// What --kv calls a form.
std::string_view kv_name(KvForm form);

}  // namespace basalt::qwen4exp
