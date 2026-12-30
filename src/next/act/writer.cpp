// src/next/act/writer.cpp - see writer.hpp.
#include "next/act/writer.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/protocol.hpp"
#include "next/calc/reply.hpp"
#include "next/calc/turns.hpp"

#include <algorithm>
#include <chrono>
#include <tuple>
#include <utility>

namespace basalt::next {
namespace {

using Clock = std::chrono::steady_clock;
using program::grammar::Redraw;
using protocol::emit_text;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

}  // namespace

Writer::Writer(Engine& engine, const Options& o, const TokenIds& ids)
    : engine_(engine), f_(engine.facts()), o_(o), ids_(ids), log_(o) {
    for (int64_t i = 0; i < std::max<int64_t>(o.batch, 1); ++i) drafting_.emplace_back(f_.drafts, f_.max_window, (int) o.suffix_draft, f_.context);
}

void Writer::tell_console(bool now) {
    if (console_.due(Clock::now(), now)) emit_text(console_.slot_lines());
}

program::serve::LookupCounts Writer::lookups() const {
    const ExpertUse u = engine_.expert_use();
    return {u.card, u.all, u.offloaded, u.file_blobs};
}

/// The picks up to `last` held to the grammar: the first one it refuses is drawn again, and nothing after it stands. The
/// last row that does; `dead` when the grammar allows no token there.
int Writer::hold_to_grammar(Job& j, const Reply& r, const Window& w, std::vector<int32_t>& picks, int last, bool& dead) {
    if (!j.grammar || !j.grammar->on()) return last;
    const Sent s = picks_to_send(r, w, picks.data(), last, ids_.eos);
    const int refused = j.grammar->scan(picks.data(), s.first + s.count, s.first);
    if (refused < 0) return last;
    const auto draw = [&](const std::vector<float>& bias, int32_t& token) { return token = engine_.draw_again(refused, bias.data()), true; };
    const auto logits = [&](std::vector<float>& to) { return to = engine_.logits(refused), true; };
    const Redraw verdict = j.grammar->redraw(j.ask.bias, draw, logits, picks[(size_t) refused]);
    if (verdict == Redraw::failed) throw Failure("the masked draw failed");
    dead = verdict == Redraw::dead;
    return dead ? refused - 1 : refused;
}

/// Which drafts of the reply stay though they were not drawn: none of a greedy one, a biased one or one held to a grammar.
Relaxed Writer::relaxed_rule(const Job& j) const {
    const bool exact = j.ask.how.greedy || !j.ask.bias.empty() || j.grammar;
    return {exact ? 0 : j.ask.relaxed >= 0 ? j.ask.relaxed : o_.relaxed_drafting, ids_.control, ids_.call_open, ids_.call_close};
}

Writing Writer::begin(const Job& j) {
    Writing w;
    Reply& r = w.reply;
    r.held.reserve(j.prompt.ids.size() + (size_t) j.want + (size_t) f_.max_window);
    r.held.assign(j.prompt.ids.begin(), j.prompt.ids.end() - 1);
    r.token = j.prompt.ids.back(), r.most = j.want;
    engine_.fit((int64_t) r.held.size(), j.slot < 0);   // (slots leave the caches as large as the longest)
    take_over(j);
    w.how = {j.ask.how, nullptr};
    if (!j.ask.seeded) w.how.how.seed = (uint64_t) Clock::now().time_since_epoch().count();
    w.widths.resize((size_t) f_.max_window + 1);
    w.rule = relaxed_rule(j);
    w.calling = in_call(j.prompt.ids.data(), j.prompt.ids.size(), false, w.rule);
    drafting(j).begin(j.prompt.ids);
    log_.begin(j.ask.how.temperature, f_.max_window);
    return w;
}

void Writer::take_over(const Job& j) { engine_.set_bias(j.ask.bias.empty() ? nullptr : j.ask.bias.data()); }

/// The reply's next window, with its drafts and its draws.
Window Writer::run(const Job& j, Writing& s, Drawn& drawn) {
    const int64_t at = (int64_t) s.reply.held.size();
    const Window w = next_window(s.reply, {}, drafting(j).choose(s.drafts), (int) std::min<int64_t>(f_.max_window, f_.context - at));
    const std::vector<int32_t> history = penalty_history(s.reply, w, s.how.how.penalty_last_n);
    Drawing d = s.how;
    d.how.counter = s.reply.draws, d.history = history.empty() ? nullptr : history.data();
    d.drafts = s.rule.least > 0 && w.drafts() > 0 ? w.tokens.data() + 1 : nullptr;
    if (console_.on) console_.lookups_begin(lookups());
    s.launched = Clock::now();
    drawn = engine_.window(w.tokens.data(), w.rows(), at, d);
    return w;
}

void Writer::step(Job& j, Writing& s) {
    const Clock::time_point t0 = Clock::now();
    Drafting& drafting = this->drafting(j);
    const int64_t at = (int64_t) s.reply.held.size();
    Drawn drawn;
    const Window w = run(j, s, drawn);
    const double run_ms = ms_since(s.launched);
    std::vector<int32_t> picks(drawn.picks, drawn.picks + w.rows());
    bool dead = false;
    const int standing = drawn.chances != nullptr ? last_standing(w, picks, drawn.chances, s.rule, s.calling, s.reply.relaxed) : last_standing(w, picks.data());
    const int last = hold_to_grammar(j, s.reply, w, picks, standing, dead);
    log_.rows(engine_, at, last + 1);
    Sent sent;
    std::tie(s.reply, sent) = after_window(std::move(s.reply), w, picks.data(), last, dead, ids_.eos);
    const Reply& r = s.reply;
    s.calling = in_call(picks.data() + sent.first, (size_t) sent.count, s.calling, s.rule);
    std::vector<float> chances;
    if (j.ask.logprobs >= 0 && sent.count > 0)
        chances = engine_.logprobs(sent.first, {picks.begin() + sent.first, picks.begin() + sent.first + sent.count}, j.ask.logprobs);
    // the drafter starts first: the card works while the tokens go out
    const int kept = std::max(0, last - w.forced);
    drafting.verified(kept, picks.data() + sent.first, sent.count);
    const bool drafts_next = r.finish == nullptr && f_.drafts.most > 0;
    if (drafts_next) engine_.draft_begin(r.token, (int64_t) r.held.size(), drafting.ahead(w.rows()));
    const float* const lp = chances.empty() ? nullptr : chances.data();
    emit_text(j.slot < 0 ? token_lines(picks.data(), sent, lp, j.ask.logprobs) : slot_lines(j.slot, picks.data(), sent, lp, j.ask.logprobs));
    core::progress_beat();
    const auto worth = [&](const float* chance, int made, int most) { return drafting.worth(chance, made, most); };
    s.drafts = drafts_next ? engine_.draft_end(worth) : Drafts{};
    const double ms = ms_since(t0), before = std::chrono::duration<double, std::milli>(s.launched - t0).count();
    log_.window({w.rows(), kept, drafting.repeated(), before, run_ms, ms - before - run_ms});
    if (r.windows > 1 && r.finish == nullptr) {   // the first window, and one that ends the reply, take another time
        drafting.took(ms);
        WidthTally& t = s.widths[(size_t) w.rows()];
        ++t.windows, t.kept += kept, t.ms += ms;
    }
    if (console_.on) console_.window(std::max(j.slot, 0), w.drafts(), kept, sent.count), console_.lookups_end(lookups()), tell_console(false);
}

}  // namespace basalt::next
