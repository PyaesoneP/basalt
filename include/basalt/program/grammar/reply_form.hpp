// basalt/program/grammar/reply_form.hpp - where a model's reply holds its thinking, for the grammar guard.
#pragma once

#include <string>

namespace basalt::program::grammar {

/// The tokens of a reply's thinking, by text: a think_open ... think_close block before the answer (added tokens).
struct ReplyForm {
    std::string think_open = "<think>", think_close = "</think>";
    bool reply_opens_think = false;   ///< true when the model itself emits think_open (not prefilled by the prompt)
};

/// The running model's form (the default until a model sets its own); vocab_from_pack reads it.
void set_reply_form(const ReplyForm& form);
const ReplyForm& reply_form();

}  // namespace basalt::program::grammar
