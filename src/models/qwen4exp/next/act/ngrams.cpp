// src/models/qwen4exp/next/act/ngrams.cpp - see ngrams.hpp.
#include "models/qwen4exp/next/act/ngrams.hpp"

#include "models/qwen4exp/next/act/model.hpp"

namespace basalt::qwen4exp {

Ngrams::Ngrams(const core::ModelFile& file) {
    bk::PleIoOptions io;
    io.keepalive_ms = 40;
    const core::FileRange rows = file.range("ngram");
    const std::string index = section_text(file, "ngram.idx");
    if (rows.empty() || index.empty()) throw next::Failure("the pack has no n-gram table of its own (sections ngram and ngram.idx)");
    std::string err;
    if (!table_.open_exl3(index, rows.path, rows.offset, rows.bytes, "ngram.idx", err, io)) throw next::Failure(err);
    consts_ = table_.consts();
}

void Ngrams::ahead(int32_t token, const Past& past) { table_.prefetch_rows(ngram_rows_of({token}, past, consts_).data()); }

void Ngrams::start(const std::vector<int32_t>& tokens, const Past& past) {
    rows_ = ngram_rows_of(tokens, past, consts_);
    table_.prefetch_batch(rows_.data(), tokens.size());
}

void Ngrams::finish(float* to) {
    std::string err;
    if (!table_.gather_batch(rows_.data(), rows_.size() / (size_t) kNgramHeads, to, err)) throw next::Failure("the n-gram table: " + err);
}

void Ngrams::gather(const std::vector<int32_t>& tokens, const Past& past, float* to) {
    std::string err;
    if (!table_.gather_rows(ngram_rows_of(tokens, past, consts_).data(), tokens.size(), to, err)) throw next::Failure("the n-gram table: " + err);
}

}  // namespace basalt::qwen4exp
