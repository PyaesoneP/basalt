// src/next/calc/reply.cpp - see reply.hpp.
#include "next/calc/reply.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "program/serve/logprobs.hpp"

#include <algorithm>

namespace basalt::next {

Window next_window(const Reply& r, const std::vector<int32_t>& prompt_left, const std::vector<int32_t>& drafts, int rows) {
    Window w{{r.token}, (int) prompt_left.size()};
    w.tokens.insert(w.tokens.end(), prompt_left.begin(), prompt_left.end());
    const int most = std::clamp(rows - w.rows(), 0, (int) drafts.size());
    w.tokens.insert(w.tokens.end(), drafts.begin(), drafts.begin() + most);
    return w;
}

int last_standing(const Window& w, const int32_t* picks) {
    int last = w.forced;
    while (last + 1 < w.rows() && w.tokens[(size_t) last + 1] == picks[last]) ++last;
    return last;
}

bool in_call(const int32_t* tokens, size_t n, bool before, const Relaxed& rule) {
    for (size_t i = n; i-- > 0;)
        if (tokens[i] == rule.call_open || tokens[i] == rule.call_close) return tokens[i] == rule.call_open;
    return before;
}

int last_standing(const Window& w, std::vector<int32_t>& picks, const float* chances, const Relaxed& rule, bool calling, int64_t& relaxed) {
    int last = w.forced;
    for (; last + 1 < w.rows(); ++last) {
        const int32_t draft = w.tokens[(size_t) last + 1];
        if (draft != picks[(size_t) last]) {
            if (calling || draft >= rule.control || chances[last] < rule.least) break;
            picks[(size_t) last] = draft, ++relaxed;
        }
        calling = in_call(&draft, 1, calling, rule);
    }
    return last;
}

Sent picks_to_send(const Reply& r, const Window& w, const int32_t* picks, int last, const std::vector<int32_t>& ends) {
    Sent s{w.forced, 0};
    bool end = false;
    for (int i = w.forced; i <= last && r.sent + s.count < r.most && !end; ++i, ++s.count)
        end = std::find(ends.begin(), ends.end(), picks[i]) != ends.end();
    return s;
}

std::pair<Reply, Sent> after_window(Reply r, const Window& w, const int32_t* picks, int last, bool dead,
                                    const std::vector<int32_t>& ends) {
    const Sent s = picks_to_send(r, w, picks, last, ends);
    const bool ended = s.count > 0 && std::find(ends.begin(), ends.end(), picks[s.first + s.count - 1]) != ends.end();
    r.sent += s.count;
    r.finish = ended ? "stop" : dead ? "error" : r.sent >= r.most ? "length" : nullptr;
    // the last token sent is the next window's first: the row that would read it is not kept. After a dead end nothing
    // may have been sent, and the prompt's rows stay.
    const int keep = std::max(s.first + s.count, w.forced + 1);
    r.held.insert(r.held.end(), w.tokens.begin(), w.tokens.begin() + keep);
    r.token = picks[keep - 1];
    r.draws += (uint64_t) keep;
    ++r.windows, r.offered += w.drafts(), r.accepted += std::max(0, last - w.forced);
    return {std::move(r), s};
}

std::vector<int32_t> penalty_history(const Reply& r, const Window& w, int past) {
    std::vector<int32_t> out((size_t) w.rows() * (size_t) past);
    if (past > 0)
        kernels::penalty_rows(r.held.data(), (int64_t) r.held.size(), w.tokens.data(), w.rows(), past, out.data());
    return out;
}

std::string token_lines(const int32_t* picks, const Sent& s, const float* logprobs, int top) {
    std::string out;
    for (int i = 0; i < s.count; ++i) {
        const int32_t id = picks[s.first + i];
        if (logprobs != nullptr) out += "P" + program::serve::logprob_fields(logprobs + (size_t) i * kernels::kLogprobStride, id, top) + "\n";
        out += "T " + std::to_string(id) + "\n";
    }
    return out;
}

}  // namespace basalt::next
