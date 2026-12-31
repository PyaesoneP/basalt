// src/models/qwen4exp/next/act/model.hpp - a pack of the Qwen4 family open, its weights on the card and its embedding in RAM.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/qwen4exp/next/data/settings.hpp"
#include "models/qwen4exp/next/data/weights.hpp"
#include "next/act/device.hpp"

#include <string>

namespace basalt::qwen4exp {

class Model {
public:
    /// Reads the pack at `path`, checks it against the flags and loads its weights. Throws a Failure.
    Model(const std::string& path, const Flags& flags);
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Spec& spec() const { return pack_.spec; }
    const Settings& settings() const { return settings_; }
    const Weights& weights() const { return plan_.at; }
    const core::ModelFile& file() const { return file_; }
    /// What a client is told of the control vector; empty: there is none.
    const std::string& steering() const { return steering_; }

private:
    void load();
    void steer(const SteeringFlags& flags);

    core::ModelFile file_;
    Pack pack_;
    Settings settings_;
    WeightPlan plan_;
    std::string steering_;
    next::Region card_, ram_;
};

/// A section of the pack as text; empty when there is none.
std::string section_text(const core::ModelFile& file, const char* name);

}  // namespace basalt::qwen4exp
