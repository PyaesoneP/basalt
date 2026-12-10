// tests/model/adapter_registry_test.cpp - the adapter registry: lookup by architecture, the replaced guard, and the
// geometry a model reads from its own metadata (Flash-Next's `qwen4exp.*`). Host only: no model and no runtime are linked.
#include "../core/gguf_fixture.hpp"
#include "basalt/model/adapter.hpp"
#include "meta_adapters.hpp"

#include <cstdio>
#include <filesystem>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using namespace basalt;
    test::register_meta_adapters();
    check(model::find_adapter("qwen4exp") != nullptr, "the adapter is registered");
    check(model::find_adapter("llama") == nullptr, "an unknown architecture has no adapter");

    const auto dir = std::filesystem::temp_directory_path() / "basalt_adapter_registry_test";
    std::filesystem::create_directories(dir);
    using namespace fixture;

    write(dir / "other.gguf", {str("general.architecture", "llama")}, {});
    check(model::check_architecture(GgufFile((dir / "other.gguf").string())).find("no model adapter") != std::string::npos,
          "an unregistered architecture is refused by name");

    write(dir / "qwen.gguf", {str("general.architecture", "qwen4exp")}, {});
    check(model::check_architecture(GgufFile((dir / "qwen.gguf").string())).find("block_count") != std::string::npos,
          "qwen4exp without its keys is refused");

    const std::vector<Kv> qw = {str("general.architecture", "qwen4exp"), u32("qwen4exp.block_count", 48),
                                u32("qwen4exp.embedding_length", 2560), u32("qwen4exp.expert_count", 512),
                                u32("qwen4exp.expert_used_count", 10), u32("qwen4exp.attention.head_count", 24),
                                u32("qwen4exp.attention.head_count_kv", 2)};
    write(dir / "qw.gguf", qw, {});
    const GgufFile g((dir / "qw.gguf").string());
    const std::string why = model::check_architecture(g);
    check(why.empty(), "qwen4exp with its keys validates");
    if (!why.empty()) std::printf("     (said: %s)\n", why.c_str());
    std::string err;
    const model::ModelAdapter* a = model::adapter_for(g, err);
    check(a != nullptr && std::string(a->arch()) == "qwen4exp", "adapter_for picks qwen4exp");
    if (a) {
        const model::ModelDesc d = a->describe(g);
        check(d.n_expert == 512 && d.n_expert_used == 10, "describe() reads the experts from the metadata");
    }
    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
