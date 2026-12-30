// src/models/qwen4exp/next/act/ngrams.cpp - see ngrams.hpp.
#include "models/qwen4exp/next/act/ngrams.hpp"

#include "basalt/log.hpp"
#include "models/qwen4exp/next/act/model.hpp"

namespace basalt::qwen4exp {

Ngrams::Ngrams(const core::ModelFile& file, const NgramReads& how) {
    bk::PleIoOptions io;
    io.keepalive_ms = 40;
    if (how.in_ram) io.mode = bk::PleIo::Mmap, io.lock = true, io.keepalive_ms = 0;
    io.max_inflight = (uint32_t) how.inflight, io.cache_rows = (uint64_t) how.cached;
    const core::FileRange rows = file.range("ngram");
    const std::string index = section_text(file, "ngram.idx");
    std::string err;
    const bool open = index.empty() ? file.register_gguf_view(err) && table_.open(file.path(), err, io)   // (it is among the pack's tensors)
        : index.starts_with("basalt fp8 ngram") ? table_.open_fp8(index, "ngram.idx", err, io)
                                                : table_.open_exl3(index, rows.path, rows.offset, rows.bytes, "ngram.idx", err, io);
    if (!open) throw next::Failure(err);
    if (how.in_ram && !table_.locked()) basalt::log::warn("basalt qwen4exp", "the n-gram table is not locked in RAM: its rows may be read from the drive again");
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
