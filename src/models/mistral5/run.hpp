// src/models/mistral5/run.hpp - a Mistral 5 engine's start (Adapter::run).
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

namespace basalt::models::mistral5 {

/// Loads the pack o.model names and runs the engine: the generate mode (o.tokens), or --serve.
int run_model(program::CommonOptions& o, const model::ModelAdapter::PreTokenizer& pre);

}  // namespace basalt::models::mistral5
