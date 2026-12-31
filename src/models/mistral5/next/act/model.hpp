// src/models/mistral5/next/act/model.hpp - a Mistral 5 pack open, its weights on the card and its embedding in RAM.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/mistral5/next/data/settings.hpp"
#include "models/mistral5/next/data/weights.hpp"
#include "next/act/device.hpp"

#include <string>

namespace basalt::mistral5 {

class Model {
public:
    /// Reads the pack at `path`, checks it against the flags and loads its weights. Throws a Failure.
    Model(const std::string& path, const Flags& flags);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Spec& spec() const { return pack_.spec; }
    const Pack& pack() const { return pack_; }
    const Settings& settings() const { return settings_; }
    const Weights& weights() const { return plan_.at; }
    core::ModelFile& file() { return file_; }
    int fd() const { return fd_; }
    uint64_t bytes_on_card() const { return card_.bytes(); }

    /// A read used the head's memory; head_back reads the head into it again before a window needs it.
    void lend_head() { head_lent_ = true; }
    void head_back(next::Device& card);

private:
    core::ModelFile file_;
    Pack pack_;
    Settings settings_;
    int fd_ = -1;
    WeightPlan plan_;
    next::Region card_, ram_;
    bool head_lent_ = false;
};

}  // namespace basalt::mistral5
