// src/models/qwen4exp/next/calc/ngrams.hpp - which rows of the n-gram table tokens read.
#pragma once

#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "models/qwen4exp/next/data/spec.hpp"

#include <array>
#include <vector>

namespace basalt::qwen4exp {

/// The two tokens before a position, the earlier one first (-1: there is none).
using Past = std::array<int32_t, 2>;
constexpr Past kNoPast{bk::TOKEN_NULL, bk::TOKEN_NULL};
/// `p` after `n` more tokens.
Past past_after(Past p, const int32_t* tokens, int64_t n);

/// [token][kNgramHeads] the rows of `tokens`, which follow `past`.
std::vector<uint32_t> ngram_rows_of(const std::vector<int32_t>& tokens, Past past, const bk::PleConsts& c);

}  // namespace basalt::qwen4exp
