// src/models/qwen4exp/next/calc/ngrams.cpp - see ngrams.hpp.
#include "models/qwen4exp/next/calc/ngrams.hpp"

namespace basalt::qwen4exp {

Past past_after(Past p, const int32_t* tokens, int64_t n) {
    for (int64_t i = n < 2 ? 0 : n - 2; i < n; ++i) p = {p[1], tokens[i]};
    return p;
}

std::vector<uint32_t> ngram_rows_of(const std::vector<int32_t>& tokens, Past past, const bk::PleConsts& c) {
    std::vector<int32_t> before;
    for (const int32_t& t : tokens) {
        before.insert(before.end(), past.begin(), past.end());
        past = past_after(past, &t, 1);
    }
    std::vector<uint32_t> rows(tokens.size() * (size_t) kNgramHeads);
    bk::ngram_rows(tokens.data(), before.data(), (int) tokens.size(), c, rows.data());
    return rows;
}

}  // namespace basalt::qwen4exp
