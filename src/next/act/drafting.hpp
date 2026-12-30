// src/next/act/drafting.hpp - which drafts a window verifies, and how many: the drafter's, or what followed an earlier
// repeat of the text. The choice never changes a reply, only what it takes to write it.
//
// Threads: the caller's.
#pragma once

#include "basalt/core/draft_cum.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"
#include "next/data/engine.hpp"

#include <memory>

namespace basalt::next {

class Drafting {
public:
    /// `repeats`: the tokens a repeat has at least (0: none are looked for); `context`: the text's most.
    Drafting(const DraftRule& rule, int max_window, int repeats, int64_t context);

    /// A reply begins behind `ids`.
    void begin(const std::vector<int32_t>& ids);
    /// The next window's drafts, the drafter having made `made`.
    std::vector<int32_t> choose(const Drafts& made);
    /// The first `kept` of them stood, and the window's `n` picks at `sent` are the reply's: told before the drafter goes on.
    void verified(int kept, const int32_t* sent, int n);
    /// Whether that window's drafts came from a repeat.
    bool repeated() const { return repeat_; }
    /// The time from that window's start to the next one's.
    void took(double ms);
    /// The drafts to ask for behind a window of `rows` rows.
    int ahead(int rows) const;
    /// Whether a window can hold draft `made` with these chances, so that another after it pays.
    bool worth(const float* chance, int made, int most) const;

private:
    DraftRule rule_;
    spec::DraftPolicy policy_;                    // over all requests
    std::unique_ptr<spec::SuffixDrafter> repeats_;
    core::DraftCumAdapt joint_;                   // the reply's
    int max_window_ = 1;
    // the window under way
    std::vector<float> chance_;
    int drafts_ = 0, kept_ = 0, match_ = 0;
    bool repeat_ = false;
};

}  // namespace basalt::next
