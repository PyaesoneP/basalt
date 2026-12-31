// src/next/data/prompt.hpp - a prompt and the conversations it may go on from.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::next {

/// A picture in a conversation: its first position, and a key of its grid and rows.
struct Image {
    int64_t start = 0;
    uint64_t key = 0;
    bool operator==(const Image&) const = default;
};

/// Tokens with the pictures among them, and whether the control vector applied, where there is one.
struct Text {
    std::vector<int32_t> ids;
    std::vector<Image> images;
    bool steered = true;
};

/// A pack's control tokens. -1: it has none.
struct TokenIds {
    std::vector<int32_t> eos;             ///< what ends a reply
    int64_t turn = -1, reply_role = -1;   ///< what opens a chat turn, and the role after it that opens the model's
    int64_t tail_role = -1;               ///< the role of a short turn that a server adds before the reply
    bool turn_is_users = false;           ///< `turn` opens the user's turns alone: what the next one shares ends at the last token
    int64_t image_pad = -1, video_pad = -1;
    int64_t call_open = -1, call_close = -1;   ///< the tags around a tool call
    int64_t control = INT64_MAX;          ///< the lowest id of a control token
};

/// Where a prompt's read passes a point worth a checkpoint; -1: none.
struct TurnStops {
    int64_t root = -1;    ///< the end of the system prompt, which every chat of a client shares
    int64_t media = -1;   ///< the end of the last picture, where a question about it begins
    int64_t turn = -1;    ///< the end of the history the chat's next turn repeats
};

/// Where a prompt goes on: `at` tokens are held, by the live conversation or by checkpoint `checkpoint`.
struct Resume {
    int64_t at = 0;
    int checkpoint = -1;
};

}  // namespace basalt::next
