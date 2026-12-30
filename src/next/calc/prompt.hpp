// src/next/calc/prompt.hpp - what of a prompt is held already, where its read stops, and whether it fits.
#pragma once

#include "next/data/prompt.hpp"

#include <functional>
#include <string>
#include <string_view>

namespace basalt::next {

/// Whether `held` is the start of `prompt`, short of its last token: that one always starts the first window.
bool continues(const Text& held, const Text& prompt);
/// The longest start of `prompt` held: the live conversation (null: none) or one of `checkpoints`.
Resume resume_point(const Text* live, const std::vector<const Text*>& checkpoints, const Text& prompt);

/// A prompt whose first `until` tokens gave way to held ones that spell the same bytes, `longer` more of them.
struct Respelled {
    std::vector<int32_t> ids;   ///< empty: it stays as it is
    int64_t until = 0, longer = 0;
};
/// A model may write a reply in other pieces than the tokenizer cuts it into, and a client sends the reply back as text:
/// the ids of `held` stand for the tokens of `prompt` that spell the same. Not when the prompt grows past the room for
/// `want` tokens in `context`, or has pictures. `bytes`: what an ordinary token spells.
Respelled respelled(const Text& held, const Text& prompt, int64_t want, int64_t context,
                    const std::function<std::string_view(int32_t)>& bytes);

/// The stops of a read from `resume` on. `reply`: where the reply the prompt ends with starts (-1: none). `least_root`:
/// a system prompt shorter than this is read again rather than kept (0: never kept).
TurnStops turn_stops(const Text& prompt, int64_t resume, int64_t reply, const TokenIds& tokens, int64_t least_root);
/// The same as positions, ascending, each once.
std::vector<int64_t> stop_positions(const TurnStops& s);
/// More stops among `stops`, `every` rows after one another or as far as `most` of them in all reach over [from, last): a long
/// prompt that is broken off, or comes back changed, goes on from one of them.
std::vector<int64_t> spaced_stops(const std::vector<int64_t>& stops, int64_t from, int64_t last, int64_t every, int64_t most);

/// The tokens a request may write after a prompt of `n`: `want`, or what the context leaves with `clip`. The refusal's
/// line in `refusal` when it does not fit.
int64_t room_to_write(int64_t n, int64_t want, bool clip, int64_t context, std::string& refusal);

/// The checkpoint that leaves when `most` are kept and one more comes, by when each was last used; -1: none has to. The
/// first one, the chat's root, stays while there is another.
int checkpoint_to_drop(const std::vector<uint64_t>& used, int64_t most);

}  // namespace basalt::next
