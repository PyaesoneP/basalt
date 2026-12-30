// src/next/act/texts.cpp - see texts.hpp.
#include "next/act/texts.hpp"

#include "basalt/core/model_file.hpp"
#include "next/act/failure.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::next {

std::string_view Texts::spelled(int32_t id) const {
    const bool plain = no_text.empty() && id >= 0 && (size_t) id < tokenizer.vocab_size() && !tokenizer.is_special(id);
    return plain ? std::string_view(tokenizer.token_bytes(id)) : std::string_view();
}

Texts load_texts(const Options& o, const ModelTraits& m, const std::vector<int32_t>& ends, int vocab) {
    Texts out;
    core::ModelFile file;
    std::string err;
    if (!file.open(o.model, err) || !file.load_meta(err)) throw Failure("--model: " + err);
    const auto table = [&](const char* name) {
        std::vector<uint8_t> bytes;
        std::string why;
        if (!core::read_range(file.range(std::string("tokenizer/") + name), bytes, why)) err = why;
        return std::string(bytes.begin(), bytes.end());
    };
    err.clear();
    const std::string words = table("vocab.json"), merges = table("merges.txt"), types = table("token_type.json"),
                      rules = table("tokenizer.json");
    const auto named = std::ranges::find_if(m.pretokenizers, [&](const PreTokenizer& p) {
        return rules.find("\"pre\": \"" + p.name + "\"") != std::string::npos;
    });
    if (!err.empty() || named == m.pretokenizers.end()) {
        out.no_text = "this pack has no tokenizer tables this engine can read";
    } else {
        out.tokenizer.set_pretokenize(named->split);
        out.tokenizer.set_ignore_merges(named->whole_pieces);
        if (!out.tokenizer.load(words, merges, types, err)) out.no_text = err;
    }

    program::grammar::set_tool_form(m.tool_form);
    program::grammar::set_reply_form(m.reply_form);
    if (o.grammar != "on") return out;
    err.clear();
    out.grammar.emplace();
    if (!program::grammar::vocab_from_pack(words, types, (size_t) vocab, ends, *out.grammar, err)) throw Failure("--grammar on: " + err);
    return out;
}

}  // namespace basalt::next
