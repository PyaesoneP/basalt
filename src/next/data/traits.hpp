// src/next/data/traits.hpp - how a model's text is written: its control tokens by name, its calls and its thinking.
#pragma once

#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "next/data/options.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace basalt::next {

/// The names are texts of the pack's vocabulary; one `*` in a name stands for any text.
/// How a pack's text becomes the pieces BPE merges.
struct PreTokenizer {
    std::string name;                  ///< its name in the pack's tokenizer.json
    void (*split)(const char* text, size_t size, std::vector<size_t>& ends) = nullptr;
    bool whole_pieces = false;         ///< a piece that is a vocabulary entry is that token
};

struct ModelTraits {
    std::string arch;                  ///< the pack's general.architecture
    std::vector<std::string> eos;
    std::string turn, reply_role;      ///< what opens a chat turn, and the role after it that opens the model's reply
    bool turn_is_users = false;        ///< `turn` opens the user's turns alone
    std::string image_pad, video_pad;  ///< what stands for a picture's rows, for a video group's
    std::string call_open, call_close; ///< the tags around a tool call, where they are tokens
    int max_slots = 1;                 ///< requests that decode together at most
    program::grammar::ToolForm tool_form;
    program::grammar::ReplyForm reply_form;
    std::vector<PreTokenizer> pretokenizers;   ///< those the model's packs may name
    std::vector<Option> options;       ///< the command line's options that only this model takes
    int spec = 0;                      ///< --spec where the command line has none and the pack a drafter
    std::string drafter;               ///< the pack's section that says it has one
    std::string quality_flags;         ///< what basalt-bench's quality gate starts it with, space separated
    int quality_window = 1;            ///< the widest window that gate scores on it (0: what the gate is asked for)
};

}  // namespace basalt::next
