// Mistral 5 adapter: registers the architecture, validates and describes the file from its `mistral5.*` metadata, and
// names the model's tokenizer split, tool-call and reply forms. The model runs itself (run()).
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"

#include <cstdlib>
#include "models/mistral5/meta.hpp"
#include "models/mistral5/options.hpp"
#include "models/mistral5/run.hpp"

#include "pretok_cased.hpp"

namespace basalt::models::mistral5 {
namespace {

// The release's Tekken expression: the cased letter runs without contractions, the digits in groups of three from the
// run's end (program/tokenizer/pretok_cased.hpp).
void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    int run(program::CommonOptions& o, std::vector<program::GpuCard>&) const override { return run_model(o, pretokenizer()); }
    // --spec N: windows of up to N rows, the MTP block drafting N - 1 tokens after each (at most kMaxDrafts)
    // --prefill-chunk N: a prompt chunk's rows (0: decode windows only)
    // --kv fp8|int8: the sparse attention's KV rows
    // --kv-resident N: those of the first N positions on the card, the others in page-locked RAM (0: all on the card)
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (name == "--spec") o.spec = std::atoi(args.next("--spec"));
        else if (name == "--kv") o.kv = args.next("--kv");   // fp8 (the default) or int8
        else if (name == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
        else if (name == "--prefill-chunk") static_cast<Options&>(o).prefill_chunk = std::atoi(args.next("--prefill-chunk"));
        else if (name == "--expert-profile-save")
            static_cast<Options&>(o).expert_profile_save = args.next("--expert-profile-save");
        else if (name == "--prefill-layer-major")
            static_cast<Options&>(o).prefill_layer_major = std::atoll(args.next("--prefill-layer-major"));
        else return false;
        return true;
    }
    std::unique_ptr<program::CommonOptions> make_options() const override { return std::make_unique<Options>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mistral5"}; }
    // A call: [TOOL_CALLS]NAME[ARGS]{json arguments}, each call with its own [TOOL_CALLS].
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.trigger = "[TOOL_CALLS]";
        return f;
    }
    // A reply's thinking: [THINK] ... [/THINK], then the answer (the model writes [THINK] itself).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "[THINK]";
        f.think_close = "[/THINK]";
        f.reply_opens_think = true;
        return f;
    }
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "mistral5";
        p.split = pretok_mistral5;
        p.ignore_merges = true;
        return p;
    }
    // one card, or the experts' blocks of layers on peer cards
    program::GpuModes gpu_modes() const override { return {2, 0, 0}; }
    int max_slots() const override { return 1; }
    // </s> ends a reply, [INST] opens a user turn, runs of [IMG] hold a picture's rows.
    model::TokenNames token_names() const override { return {{"</s>"}, "[INST]", "[IMG]", "", ""}; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::mistral5
