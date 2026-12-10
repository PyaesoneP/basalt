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

    // a pack of the family: its widths under its own architecture id
    const auto pack = [&](const char* arch, uint32_t layers, uint32_t embd, uint32_t ne, uint32_t k, uint32_t heads,
                          uint32_t gdn_v, uint32_t ff, uint32_t lr) {
        const std::string p = std::string(arch) + ".";
        return std::vector<Kv>{str("general.architecture", arch), u32(p + "block_count", layers),
                               u32(p + "embedding_length", embd), u32(p + "expert_count", ne),
                               u32(p + "expert_used_count", k), u32(p + "attention.head_count", heads),
                               u32(p + "attention.head_count_kv", 2), u32(p + "ssm.time_step_rank", gdn_v),
                               u32(p + "expert_feed_forward_length", ff), u32(p + "hyper_connection.low_rank", lr)};
    };
    const std::vector<Kv> qw = pack("qwen4exp", 48, 2560, 512, 10, 24, 48, 640, 320);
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
    // Qwen4-35B-A3B: its converter names it qwen4moe; the same adapter, its keys under its own prefix
    write(dir / "a3b.gguf", pack("qwen4moe", 40, 2048, 256, 8, 16, 32, 512, 256), {});
    const GgufFile g3((dir / "a3b.gguf").string());
    const std::string why3 = model::check_architecture(g3);
    check(why3.empty(), "a qwen4moe pack of the A3B widths validates");
    if (!why3.empty()) std::printf("     (said: %s)\n", why3.c_str());
    const model::ModelAdapter* a3 = model::adapter_for(g3, err);
    check(a3 != nullptr && a3 == a, "adapter_for picks the qwen4exp adapter for qwen4moe");
    if (a3) {
        const model::ModelDesc d = a3->describe(g3);
        check(d.n_layers == 40 && d.n_embd == 2048 && d.n_expert == 256 && d.n_expert_used == 8,
              "describe() reads the A3B pack's geometry");
    }
    // widths of neither shape (Flash-Next's hidden size with A3B's heads) are refused, naming the widths
    write(dir / "mixed.gguf", pack("qwen4exp", 48, 2560, 512, 10, 16, 48, 640, 320), {});
    check(model::check_architecture(GgufFile((dir / "mixed.gguf").string())).find("none of the built shapes") !=
              std::string::npos, "widths of no built shape are refused");
    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
