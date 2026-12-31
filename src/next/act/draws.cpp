// src/next/act/draws.cpp - see draws.hpp.
#include "next/act/draws.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/program.hpp"

namespace basalt::next {
namespace bk = kernels;

namespace {
/// What the sampler chooses its kernels and their scratch by: all but the seed, the place in the text and the addresses.
std::vector<double> kind_of(int rows, bool compared, const bk::SamplerParams& h) {
    return {(double) rows, compared ? 1.0 : 0.0, (double) h.top_k, h.top_p, h.min_p, h.temperature, h.tfs_z, h.typical_p, h.top_a, h.xtc_prob, h.dyna_low, h.dyna_high,
            h.smooth_factor, (double) h.penalty_last_n, h.logit_bias != nullptr ? 1.0 : 0.0, h.greedy ? 1.0 : 0.0};
}
}  // namespace

Draws::Draws(Device& card, int vocab, int rows) : card_(card), vocab_(vocab), most_(rows) {
    const auto lay = [&](Cursor& c) {
        bias_ = take<float>(c, vocab), other_bias_ = take<float>(c, vocab);
        scratch_ = take<float>(c, (int64_t) bk::row_logprobs_scratch_floats(rows, vocab));
    };
    region_ = Region::on_card(measure(lay), "out of device memory for the sampler");
    Cursor c{region_.at()};
    lay(c);
    const auto lay_host = [&](Cursor& m) {
        picks_ = take<int32_t>(m, rows + 1), asked_ = take<int32_t>(m, rows);
        chances_ = take<float>(m, (int64_t) rows * bk::kLogprobStride), likely_ = take<float>(m, rows);
    };
    host_ = Region::on_host(measure(lay_host), Host::Mapped, "cannot page-lock the picks");
    Cursor m{host_.at()};
    lay_host(m);
}

void Draws::set_bias(const float* bias) {
    biased_ = bias != nullptr;
    if (biased_) card_.upload(bias_, bias, (size_t) vocab_ * 4);
}

void Draws::prepare(const float* logits, int rows, const Drawing& d) {
    asked_logits_ = logits, asked_rows_ = rows, how_ = d.how;
    how_.logit_bias = biased_ ? bias_ : nullptr;
    if (d.history == nullptr) how_.penalty_last_n = 0;
    compared_ = d.drafts != nullptr && rows > 1 && !how_.greedy;
    if (compared_) std::copy(d.drafts, d.drafts + rows - 1, asked_);
    const int past = how_.penalty_last_n;
    const uint64_t most = (uint64_t) most_ * (uint64_t) past * 4;
    if (history_.bytes() < most) {
        card_.finish(0);
        history_ = Region::on_card(most, "out of device memory for the sampling history");
    }
    if (past > 0) card_.upload(history_.as(), d.history, (size_t) rows * (size_t) past * 4);
    if (!seen_.insert(kind_of(rows, compared_, how_)).second) return;
    launch(logits, rows);
    card_.finish(0);
}

Drawn Draws::draw() {
    logits_ = asked_logits_, rows_ = asked_rows_;
    launch(logits_, rows_);
    return {picks_, compared_ ? likely_ : nullptr};
}

void Draws::launch(const float* logits, int rows) {
    const int past = how_.penalty_last_n;
    const int32_t* const before = past > 0 ? history_.as<int32_t>() : nullptr;
    Program p;
    if (compared_) on(p).launch<&bk::sample_tokens_probe>(logits, rows, vocab_, before, past, how_, picks_, asked_, rows - 1, likely_);
    else on(p).launch<&bk::sample_tokens>(logits, rows, vocab_, before, past, how_, picks_);
    card_.run(p);
}

const float* Draws::row(int first, int n) const {
    if (first < 0 || n < 1 || first + n > rows_) throw Failure("the last window has no such row");
    return logits_ + (int64_t) first * vocab_;
}

int32_t Draws::again(int row, const float* bias) {
    const float* const from = this->row(row, 1);
    bk::SamplerParams how = how_;
    if (bias != nullptr) {
        card_.upload(other_bias_, bias, (size_t) vocab_ * 4);
        how.logit_bias = other_bias_;
    }
    how.counter += (uint64_t) row;
    const int past = how.penalty_last_n;
    int32_t* const to = picks_ + most_;
    Program p;
    on(p).launch<&bk::sample_tokens>(from, 1, vocab_, past > 0 ? history_.as<int32_t>() + (int64_t) row * past : nullptr, past, how, to);
    card_.run(p);
    card_.finish(0);
    return *to;
}

std::vector<float> Draws::logprobs(int row, const std::vector<int32_t>& picks, int top) {
    const int n = (int) picks.size();
    const float* const from = this->row(row, n);
    std::copy(picks.begin(), picks.end(), asked_);
    Program p;
    on(p).launch<&bk::row_logprobs>(from, n, vocab_, asked_, top, chances_, scratch_);
    card_.run(p);
    card_.finish(0);
    return {chances_, chances_ + (int64_t) n * bk::kLogprobStride};
}

std::vector<float> Draws::logits(int row) {
    std::vector<float> out((size_t) vocab_);
    Program p;
    on(p).copy(out.data(), this->row(row, 1), out.size() * 4, Way::CardToHost);
    card_.run(p);
    card_.finish(0);
    return out;
}

}  // namespace basalt::next
