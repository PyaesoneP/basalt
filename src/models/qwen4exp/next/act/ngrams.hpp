// src/models/qwen4exp/next/act/ngrams.hpp - the n-gram table's rows, read from the drive while the card works.
//
// Threads: the caller's, beside the table's readers.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/qwen4exp/next/calc/ngrams.hpp"
#include "models/qwen4exp/next/data/settings.hpp"

namespace basalt::qwen4exp {

class Ngrams {
public:
    Ngrams(const core::ModelFile& file, const NgramReads& how);

    /// Starts reading the rows of a token a window will likely have, after `past`.
    void ahead(int32_t token, const Past& past);
    /// Starts reading the rows of a window's tokens, what ahead() read among them.
    void start(const std::vector<int32_t>& tokens, const Past& past);
    /// [token][width] what start() asked for.
    void finish(float* to);
    /// [token][width] of many tokens at once, on any thread while nothing else is asked for.
    void gather(const std::vector<int32_t>& tokens, const Past& past, float* to);
    /// The drive is kept awake from now on for a while.
    void stay_awake() { table_.rearm_keepalive(); }

private:
    bk::PleTable table_;
    bk::PleConsts consts_{};
    std::vector<uint32_t> rows_;
};

}  // namespace basalt::qwen4exp
