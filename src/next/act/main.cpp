// src/next/act/main.cpp - the program: the options read, the card chosen, the model started, then its requests or one prompt.
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/gpu_select.hpp"
#include "next/act/engine.hpp"
#include "next/act/generate.hpp"
#include "next/act/serve.hpp"
#include "next/calc/options.hpp"
#include "next/calc/vocabulary.hpp"
#include "basalt_git.h"
#include "program/cli/serve.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

// one line a model of this build, written by cmake/models.cmake
#define BASALT_BUILT_MODEL(arch) \
    namespace basalt::arch { next::ModelEntry model_entry(); }
#include "next_models.inc"
#undef BASALT_BUILT_MODEL

namespace basalt::next {
namespace {

constexpr const char* kTag = "basalt";

std::vector<ModelEntry> models() {
    return {
#define BASALT_BUILT_MODEL(arch) basalt::arch::model_entry(),
#include "next_models.inc"
#undef BASALT_BUILT_MODEL
    };
}

std::string help() {
    std::vector<ModelTraits> traits;
    for (const ModelEntry& m : models()) traits.push_back(m.traits);
    return option_help(traits);
}

/// The model --model names: its entry, its vocabulary and whether the pack has a drafter; an empty entry without --model.
struct Named {
    ModelEntry entry;
    core::Json vocabulary;
    bool drafts = false;
};

Named find_model(const std::string& path) {
    if (path.empty()) return {};
    core::ModelFile file;
    std::string err;
    std::vector<uint8_t> text;
    if (!file.open(path, err) || !file.load_meta(err)) throw Failure("--model: " + err);
    const core::Json* kv = file.meta().get("gguf_kv");
    const core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    const std::string name = arch ? arch->s : "";
    for (ModelEntry& m : models()) {
        if (m.traits.arch != name) continue;
        Named out{m, {}, !m.traits.drafter.empty() && file.range(m.traits.drafter).bytes > 0};
        if (!core::read_range(file.range("tokenizer/vocab.json"), text, err) ||
            !core::parse_json((const char*) text.data(), text.size(), out.vocabulary, err))
            throw Failure("the pack's vocabulary: " + err);
        return out;
    }
    throw Failure("--model: this build runs no '" + name + "' model");
}

/// The card, before any CUDA call; false when printing the choice was all that was asked.
bool choose_card(const Options& o, const Named& model) {
    const ModelTraits& m = model.entry.traits;
    bool known = false;
    const std::vector<program::GpuCard> cards = program::visible_gpus(known);
    const program::GpuChoice choice = program::choose_gpu(o.gpu, cards, known);
    if (o.gpu_plan) {
        program::StartPlan plan;
        plan.arch = m.arch, plan.spec = window_rows(o, m, model.drafts), plan.max_context = o.max_context, plan.lossy = o.lossy;
        plan.quality_flags = m.quality_flags, plan.quality_window = m.quality_window;
        std::printf("%s\n", program::gpu_plan_json(cards, choice, plan).c_str());
        if (choice.error.empty()) return false;
    }
    if (!choice.error.empty()) throw Failure(choice.error);
    if (!choice.warning.empty()) log::warn(kTag, "%s", choice.warning.c_str());
    program::apply_gpu(cards, choice.card);
    int seen = 0, driver = 0;
    if (cudaGetDeviceCount(&seen) != cudaSuccess || seen < 1)
        throw Failure(program::gpu_label(cards, choice.card) + ": CUDA does not see it");
    (void) cudaDriverGetVersion(&driver);
    log::info(kTag, "%s, %s, CUDA driver %d.%d", platform::host_os_name().c_str(), program::gpu_label(cards, choice.card).c_str(),
              driver / 1000, driver % 1000 / 10);
    return true;
}

std::vector<int32_t> prompt_of(const Options& o) {
    std::string text = o.tokens, err;
    if (!o.tokens_file.empty()) {
        std::ifstream in(o.tokens_file);
        if (!in) throw Failure("cannot open " + o.tokens_file);
        text.assign(std::istreambuf_iterator<char>(in), {});
    }
    std::vector<int32_t> ids = read_ids(text, err);
    if (!err.empty()) throw Failure("the prompt: " + err + " (--tokens or --tokens-file)");
    return ids;
}

int run(const std::vector<std::string>& args) {
    std::string path;
    for (size_t i = 0; i + 1 < args.size(); ++i)
        if (args[i] == "--model") path = args[i + 1];
    const Named model = find_model(path);
    const Options o = read_options(args, model.entry.traits.options);
    if (!o.error.empty() && !o.help) log::error(kTag, "%s", o.error.c_str());
    if (o.help || !o.error.empty()) return log::raw_text(help()), o.help ? 0 : 2;
    const TokenIds ids = token_ids(model.entry.traits, model.vocabulary, o);
    if (const std::string why = refusal(o, model.entry.traits, ids); !why.empty()) throw Failure(why);
    if (!choose_card(o, model)) return 0;
    if (model.entry.open == nullptr) throw Failure("--model FILE.basalt is required");
    if (!kernels::cpu::cpu_kernels_ok())
        throw Failure("this CPU (" + kernels::cpu::cpu_name() + ") has no AVX2 with FMA and F16C, which the experts in RAM need");

    for (const Option* row : lossy_options(o, model.entry.traits.options))
        log::warn(kTag, "%s %s: the replies are no longer the model's own", row->name, row->lossy);
    platform::set_ram_reserve((uint64_t) o.ram_reserve_mib << 20);
    if (o.serve) platform::start_memory_watchdog(1ull << 30);   // a load that exhausts the RAM ends here
    const std::vector<int32_t> prompt = o.serve ? std::vector<int32_t>{} : prompt_of(o);
    const auto t0 = std::chrono::steady_clock::now();
    const std::unique_ptr<Engine> engine = model.entry.open(o);
    log::info(kTag, "started in %.1f s", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (o.serve) {
        Texts texts = load_texts(o, model.entry.traits, ids.eos, engine->facts().vocab);
        return serve(*engine, o, ids, texts, std::string(BASALT_BENCH_GIT) + (BASALT_BENCH_DIRTY ? "-dirty" : ""));
    }
    generate(*engine, o, prompt, ids.eos);
    engine->save_learned("the run's end");
    return 0;
}

}  // namespace
}  // namespace basalt::next

int main(int argc, char** argv) {
    using namespace basalt;
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // what was printed before a crash is out
    const std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() == 1 && args[0] == "--version") return std::printf("v%s\n", BASALT_VERSION), 0;
    if (!args.empty() && args[0] == "serve") return program::cli::serve_subcommand(argc, argv);
    platform::install_crash_handler();
    platform::prefer_oom_victim();   // the kernel ends this process first, not the rest of the machine
    // kernels load on first use: all of them up front would hold device memory for code that never runs
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) platform::set_env("CUDA_MODULE_LOADING", "LAZY");
    try {
        return next::run(args);
    } catch (const std::exception& e) {
        log::error("basalt", "%s", e.what());
        return 2;
    }
}
