// include/basalt/program/run_info.hpp - labels a run reports: the CPU, the pack's quant, and JSON
// string quoting. Host only.
#pragma once

#include <string>

namespace basalt::program {

/// The cpu field from the OS's processor string and physical core count: trademark marks, the clock, "N-Core
/// Processor" and the like are dropped, then ", N cores" is added. Empty when the name is empty.
std::string cpu_label(const std::string& raw_name, int physical_cores);

/// The quant label of a pack from its name: the last word, without the publisher's prefixes; "unknown" when empty or when that word is no format
/// name, which starts with a letter and carries a digit.
std::string pack_quant_label(const std::string& pack_name);

/// A JSON string literal, quoted the way json.dumps(ensure_ascii=False) does.
std::string json_quote(const std::string& s);

}  // namespace basalt::program
