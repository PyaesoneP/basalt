// src/next/act/drafting.cpp - see drafting.hpp.
#include "next/act/drafting.hpp"

#include "program/serve/batch_plan.hpp"

namespace basalt::next {

namespace {
constexpr double kMargin = 0.03;   // a repeat's window has to win by
constexpr int kMostMatch = 64;
}  // namespace

Drafting::Drafting(const DraftRule& rule, int max_window, int repeats, int64_t context)
    : rule_(rule), policy_(max_window, kMargin, rule.by_time), max_window_(max_window) {
    if (rule.repeats && repeats > 0) repeats_ = std::make_unique<spec::SuffixDrafter>(repeats, kMostMatch, (size_t) context + 4096);
}

void Drafting::begin(const std::vector<int32_t>& ids) {
    joint_ = {.scale = rule_.caution};
    drafts_ = kept_ = match_ = 0, repeat_ = false;
    if (repeats_) repeats_->sync(ids.data(), ids.size());
}

std::vector<int32_t> Drafting::choose(const Drafts& made) {
    const int n = (int) made.tokens.size();
    int rows = 1;
    if (rule_.by_time) rows = policy_.window(made.chance.data(), n);
    else while (rows <= n && core::draft_keep(made.chance.data(), rows - 1, joint_.th())) ++rows;
    std::vector<int32_t> tokens = made.tokens;
    chance_ = made.chance, repeat_ = false;
    if (repeats_ && n > 0) {
        std::vector<int32_t> found((size_t) max_window_);
        const int k = repeats_->propose(max_window_ - 1, found.data());
        match_ = repeats_->last_match();
        if (k > 0 && found[0] == made.tokens[0])
            if (const spec::DraftPolicy::Pick pick = policy_.choose(rows, k, match_); pick.lookup) repeat_ = true, rows = pick.t, tokens = found;
    }
    tokens.resize((size_t) rows - 1);
    drafts_ = rows - 1;
    return tokens;
}

void Drafting::verified(int kept, const int32_t* sent, int n) {
    kept_ = kept;
    if (!repeat_) joint_.observe(chance_.data(), drafts_, kept);
    if (repeats_) repeats_->append(sent, (size_t) n);
}

void Drafting::took(double ms) {
    if (rule_.by_time) policy_.observe_window(chance_.data(), drafts_ + 1, kept_, ms);
    else policy_.observe(repeat_, drafts_ + 1, kept_, match_, ms);
}

int Drafting::ahead(int rows) const { return rule_.by_time ? program::serve::drafts_ahead(rows, rule_.most + 1) : rule_.most; }

bool Drafting::worth(const float* chance, int made, int most) const {
    return rule_.by_time ? policy_.may_verify(chance, made, most) : core::draft_keep(chance, made, joint_.th());
}

}  // namespace basalt::next
