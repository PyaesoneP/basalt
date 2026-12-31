// src/next/calc/reply.hpp - a reply window by window: the tokens each one runs, and what its picks add to the reply.
#pragma once

#include "next/data/reply.hpp"

#include <string>
#include <utility>

namespace basalt::next {

/// The next window: the reply's token, what is left of the prompt after it (`prompt_left`), then as many `drafts` as keep
/// it within `rows`.
Window next_window(const Reply& r, const std::vector<int32_t>& prompt_left, const std::vector<int32_t>& drafts, int rows);

/// The last row whose pick stands: every draft before it was what the row before drew.
int last_standing(const Window& w, const int32_t* picks);
/// Whether text that begins inside a tool call (`before`) or not ends inside one.
bool in_call(const int32_t* tokens, size_t n, bool before, const Relaxed& rule);
/// The same with the drafts that `rule` keeps, each put in place of its row's pick. `calling`: the reply is inside a tool call.
int last_standing(const Window& w, std::vector<int32_t>& picks, const float* chances, const Relaxed& rule, bool calling, int64_t& relaxed);
/// The picks that would be sent with rows up to `last` standing: until the reply has its most tokens or an end token.
Sent picks_to_send(const Reply& r, const Window& w, const int32_t* picks, int last, const std::vector<int32_t>& ends);

/// The reply after the window, and the picks it sends. `dead`: the grammar allows nothing after row `last`.
std::pair<Reply, Sent> after_window(Reply r, const Window& w, const int32_t* picks, int last, bool dead,
                                    const std::vector<int32_t>& ends);

/// The tokens the penalties of each row count, `past` a row: what the caches hold, then the window's before the row; -1
/// where there are fewer.
std::vector<int32_t> penalty_history(const Reply& r, const Window& w, int past);

/// The lines of the picks sent: `T <id>` each, after `P <id> <log probability> ...` with `logprobs` rows (null: none).
std::string token_lines(const int32_t* picks, const Sent& s, const float* logprobs, int top);

}  // namespace basalt::next
