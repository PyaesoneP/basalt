// src/next/act/texts.hpp - the pack's tokenizer tables, loaded.
#pragma once

#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/tokenizer.hpp"
#include "next/data/options.hpp"
#include "next/data/traits.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::next {

struct Texts {
    program::Tokenizer tokenizer;
    std::string no_text;                              ///< why the tokenizer takes no text; empty when it does
    std::optional<program::grammar::PackVocab> grammar;   ///< with --grammar on

    /// The bytes an ordinary token spells; none for a control token.
    std::string_view spelled(int32_t id) const;
};

Texts load_texts(const Options& o, const ModelTraits& m, const std::vector<int32_t>& ends, int vocab);

}  // namespace basalt::next
