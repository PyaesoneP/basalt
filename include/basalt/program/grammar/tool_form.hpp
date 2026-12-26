// basalt/program/grammar/tool_form.hpp - how a model writes a tool call, for the tool-call grammar.
#pragma once

#include <string>

namespace basalt::program::grammar {

struct ToolForm {
    std::string call_open, call_close;
    std::string fn_open, fn_mid, fn_close;            ///< fn_open NAME fn_mid PARAMETERS fn_close
    std::string param_open, param_mid_text, param_mid_value, param_close;   ///< param_open NAME param_mid_* VALUE param_close
    std::string text_end;                             ///< what ends a parameter's free text
    /// The text that starts a call: the lazy trigger. Where the vocabulary has a control token of this text, only that
    /// token starts one, and the same text in ordinary tokens is the answer's (an example, a quote).
    std::string trigger;
    /// The arguments as one JSON object of the tool's parameter schema (the param_* fields unused): fn_open NAME fn_mid
    /// ARGUMENTS fn_close, "{name}" in fn_mid standing for the name as a JSON string. Its keys come in any order.
    bool json_args = false;
};

/// The running model's form; a tool grammar is refused until a model set it.
void set_tool_form(const ToolForm& form);
const ToolForm& tool_form();

}  // namespace basalt::program::grammar
