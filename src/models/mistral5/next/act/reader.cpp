// src/models/mistral5/next/act/reader.cpp - see reader.hpp.
#include "models/mistral5/next/act/reader.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/kernels/blas.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>

namespace basalt::mistral5 {
using next::Failure;

namespace {
constexpr int64_t kKeepRows = 4096;   // a group's rows that stay backed between reads
}  // namespace

Reader::Reader(next::Device& card, Experts& experts, Model& model, const MemoryPlan& plan)
    : card_(card), experts_(experts), model_(model), in_head_(plan.read == ReadPlace::InHead) {
    if (!in_head_) region_ = next::Region::on_card(plan.read_bytes, "out of device memory for prompt chunks");
    next::Cursor c{in_head_ ? (uint64_t) model.weights().head.w : region_.at()};
    b_ = lay_read(model.spec(), model.weights(), model.settings(), c);
    b_.s.blas = kernels::blas_open();
    std::string err;
    const uint64_t row = (uint64_t) kStreams * (uint64_t) model.spec().width * 4;
    if (!rows_.open({row}, (int64_t) b_.chunks * b_.rows, 1, err, {}, core::vmm::Backing::Host)) throw Failure(err);
    (void) prepare(0, 1, {});
}

Reader::~Reader() { kernels::blas_close(b_.s.blas); }

std::vector<ReadGroup> Reader::prepare(int64_t pos, int64_t n, const std::vector<int64_t>& stops) {
    std::vector<ReadGroup> groups = next::plan_read(pos, n, stops, b_.rows, b_.chunks);
    const int64_t keep = std::min(kKeepRows, rows_.max_cells()), want = std::max(keep, next::read_ram_rows(groups, b_.rows));
    std::string err, undo;
    // (the kept rows are a mapping of their own, so the rest can go back)
    if (!rows_.map(keep, err) || !rows_.map(want, err)) {
        (void) rows_.unmap(keep, undo);
        throw Failure("no RAM for the prompt's rows (lower --prefill-layer-major): " + err, true);
    }
    return groups;
}

void Reader::copy_experts(int layer, int next) {
    const auto read = [&](int l) {
        std::vector<next::Blob> blobs;
        for (int e = 0; e < model_.spec().experts; ++e) blobs.push_back({l, e});
        experts_.copier().start(blobs);
        reading_ = l;
    };
    if (reading_ != layer) read(layer);
    next::Program p;
    next::on(p, kExpertsIn).wait(kPassDone);   // the last pass is through the slots
    card_.run(p);
    for (int e = 0; e < model_.spec().experts; ++e) {
        experts_.copier().copy(e, slots_[(size_t) e], card_.stream(kExpertsIn));
        if ((e + 1) % kReadGroup != 0 && e + 1 != model_.spec().experts) continue;
        next::Program done;
        next::on(done, kExpertsIn).signal(kPart0 + e / kReadGroup);
        card_.run(done);
    }
    // half a layer at most is read ahead, so the copies went on only as the card finished the pass before
    core::progress_beat();
    core::progress_tick();
    if (next >= 0) read(next);   // while this pass computes
    else experts_.copier().stop(), reading_ = -1;
}

void Reader::run_group(const Card& c, const ReadPlan& r, const ReadGroup& g, const int32_t* tokens,
                       const std::vector<Overlay>& pictures, bool last, const next::ReadWatch& watch) {
    const std::vector<int32_t> in = group_inputs(tokens, g, b_.rows);
    card_.upload(b_.io, in.data(), in.size() * 4);
    card_.run(first_inputs_program(c, r, g, pictures));
    for (size_t at = 0; at < c.w.blocks.size(); ++at) {
        if (watch.stop && watch.stop()) throw Failure("mistral5: the read was stopped");
        if (const int layer = c.w.blocks[at].moe.layer; layer >= 0) {
            const int next = next_expert_layer(c.w, at + 1);
            copy_experts(layer, next < 0 && !last ? next_expert_layer(c.w, 0) : next);
        }
        card_.run(pass_program(c, r, g, at, pictures));
    }
}

void Reader::read(Card c, const Scratch& one, const std::vector<ReadGroup>& groups, const int32_t* tokens,
                  const std::vector<Overlay>& pictures, const std::vector<uint8_t*>& stops, const next::ReadWatch& watch) {
    const auto t0 = std::chrono::steady_clock::now();
    const next::BlobCopier::Totals before = experts_.copier().totals();
    if (in_head_) model_.lend_head();
    experts_.begin_window();   // a short chunk runs its experts as a window does
    slots_ = experts_.lend();
    c.use = experts_.use();
    std::exception_ptr failed;
    int64_t rows = 0;
    try {
        card_.upload(b_.slots, slots_.data(), slots_.size() * 8);
        const ReadPlan r{b_, one, model_.settings(), (float*) rows_.array(0), stops};
        for (size_t i = 0; i < groups.size(); ++i) {
            const bool last = i + 1 == groups.size();
            run_group(c, r, groups[i], tokens + rows, pictures, last, watch);
            card_.finish(kMain);
            rows += groups[i].rows;
            if (watch.progress) watch.progress(rows);
        }
    } catch (...) {
        failed = std::current_exception();
    }
    try {   // the slots go back on every way out
        experts_.copier().stop();
        reading_ = -1;
        card_.finish_all();
        std::string err;
        if (!rows_.unmap(std::min(kKeepRows, rows_.max_cells()), err)) throw Failure("the prompt's rows: " + err);
        experts_.take_back();
    } catch (...) {
        if (!failed) failed = std::current_exception();
    }
    if (failed) std::rethrow_exception(failed);
    const next::BlobCopier::Totals now = experts_.copier().totals();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt mistral5", "prompt: %lld rows layer by layer in %.2f s (%.0f rows/s); %.1f GiB of experts into the "
                      "card (%lld from the OS file cache, %.1f GiB of their pages read in first), %.2f s waiting on the pack's "
                      "reads", (long long) rows, s, (double) rows / std::max(s, 1e-9),
                      (double) (now.bytes - before.bytes) / (double) next::kGiB, (long long) (now.cached - before.cached),
                      (double) (now.missing_pages - before.missing_pages) * 4096 / (double) next::kGiB, now.wait_s - before.wait_s);
}

}  // namespace basalt::mistral5
