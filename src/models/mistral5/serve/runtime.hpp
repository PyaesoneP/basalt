// src/models/mistral5/serve/runtime.hpp - Mistral 5's server (--serve) over the shared serving loop.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

namespace basalt::models::mistral5 {

class Mistral5Model;
class Session;

/// Serves session `s` of model `m` until QUIT or stdin closes; returns the process exit code.
int serve(program::CommonOptions& o, Mistral5Model& m, Session& s, const model::ModelAdapter::PreTokenizer& pre);

}  // namespace basalt::models::mistral5
