// src/next/act/draws.hpp - tokens drawn from the last window's logits: its picks, a row drawn again under another bias, and
// what the logits say of a pick.
//
// Threads: the caller's.
#pragma once

#include "next/act/device.hpp"
#include "next/data/engine.hpp"

#include <set>
#include <vector>

namespace basalt::next {

class Draws {
public:
    /// For windows of up to `rows` rows on the card's stream 0.
    Draws(Device& card, int vocab, int rows);

    /// Added to the logits of the windows that follow, [vocab]; null: nothing.
    void set_bias(const float* bias);
    /// How the next window's `rows` rows are drawn, their logits being at `logits` then: before its launch, since this may
    /// wait for the card. A kind of draw not seen before is made once for nothing: the first launch of a kernel loads it,
    /// which would wait for a window that waits for the CPU.
    void prepare(const float* logits, int rows, const Drawing& d);
    /// Draws them, launched behind the window: the picks are there once the stream is done.
    Drawn draw();
    /// The last window has no logits to ask for.
    void clear() { rows_ = 0; }

    /// Row `row` once more, with `bias` in place of the windows' (null: with theirs).
    int32_t again(int row, const float* bias);
    std::vector<float> logprobs(int row, const std::vector<int32_t>& picks, int top);
    std::vector<float> logits(int row);

private:
    void launch(const float* logits, int rows);
    const float* row(int first, int n) const;

    Device& card_;
    int vocab_ = 0, most_ = 0;
    Region region_, history_, host_;
    float *bias_ = nullptr, *other_bias_ = nullptr, *scratch_ = nullptr;
    int32_t *picks_ = nullptr, *asked_ = nullptr;   // in mapped RAM, like the log probabilities
    float *chances_ = nullptr, *likely_ = nullptr;
    bool biased_ = false, compared_ = false;   // compared: the drafts' chances are wanted
    const float *logits_ = nullptr, *asked_logits_ = nullptr;
    int rows_ = 0, asked_rows_ = 0;
    std::set<std::vector<double>> seen_;   // the kinds of draws
    kernels::SamplerParams how_;
};

}  // namespace basalt::next
