// src/next/act/draws.hpp - tokens drawn from the last window's logits: its picks, a row drawn again under another bias, and
// what the logits say of a pick.
//
// Threads: the caller's.
#pragma once

#include "next/act/device.hpp"
#include "next/data/engine.hpp"

#include <vector>

namespace basalt::next {

class Draws {
public:
    /// For windows of up to `rows` rows on the card's stream 0.
    Draws(Device& card, int vocab, int rows);

    /// Added to the logits of the windows that follow, [vocab]; null: nothing.
    void set_bias(const float* bias);
    /// How the next window's `rows` rows are drawn: before its launch, since this may wait for the card.
    void prepare(int rows, const Drawing& d);
    /// Draws them from `logits`, launched behind the window: the picks are there once the stream is done.
    const int32_t* draw(const float* logits);
    /// The last window has no logits to ask for.
    void clear() { rows_ = 0; }

    /// Row `row` once more, with `bias` in place of the windows' (null: with theirs).
    int32_t again(int row, const float* bias);
    std::vector<float> logprobs(int row, const std::vector<int32_t>& picks, int top);
    std::vector<float> logits(int row);

private:
    const float* row(int first, int n) const;

    Device& card_;
    int vocab_ = 0, most_ = 0;
    Region region_, history_, host_;
    float *bias_ = nullptr, *other_bias_ = nullptr, *scratch_ = nullptr;
    int32_t *picks_ = nullptr, *asked_ = nullptr;   // in mapped RAM, like the log probabilities
    float* chances_ = nullptr;
    bool biased_ = false;
    const float* logits_ = nullptr;
    int rows_ = 0, asked_rows_ = 0;
    kernels::SamplerParams how_;
};

}  // namespace basalt::next
