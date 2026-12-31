// src/next/act/serve.hpp - an engine that answers requests: commands on stdin, replies on stdout.
#pragma once

#include "next/act/engine.hpp"
#include "next/act/texts.hpp"
#include "next/data/prompt.hpp"

#include <string>

namespace basalt::next {

/// Until QUIT or the end of the input; the process's exit code. `commit`: the build's, for the client.
int serve(Engine& engine, const Options& o, const TokenIds& ids, Texts& texts, const std::string& commit);

}  // namespace basalt::next
