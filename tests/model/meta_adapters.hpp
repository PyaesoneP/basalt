// tests/model/meta_adapters.hpp - registers an adapter per architecture that has the model's metadata rules and nothing
// else, so a CPU test links no model and no runtime.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/qwen4exp/meta.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::test {

class MetaAdapter final : public model::ModelAdapter {
public:
    using Validate = std::string (*)(const GgufFile&);
    using Describe = model::ModelDesc (*)(const GgufFile&);
    MetaAdapter(const char* arch, std::vector<std::string> others, Validate validate, Describe describe)
        : arch_(arch), others_(std::move(others)), validate_(validate), describe_(describe) {}
    const char* arch() const override { return arch_; }
    std::vector<std::string> other_archs() const override { return others_; }
    std::string validate(const GgufFile& g) const override { return validate_(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_(g); }
    model::TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {}; }
    model::TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    program::grammar::ToolForm tool_form() const override { return {}; }
    int run(program::CommonOptions&, std::vector<program::GpuCard>&) const override { return 2; }

private:
    const char* arch_;
    std::vector<std::string> others_;
    Validate validate_;
    Describe describe_;
};

inline void register_meta_adapters() {
    if (model::find_adapter("qwen4exp") == nullptr)
        model::register_adapter(std::make_unique<MetaAdapter>("qwen4exp", std::vector<std::string>{"qwen4moe"}, models::qwen4exp::validate_meta, models::qwen4exp::describe_meta));
}

}  // namespace basalt::test
