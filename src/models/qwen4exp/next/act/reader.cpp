// src/models/qwen4exp/next/act/reader.cpp - see reader.hpp.
#include "models/qwen4exp/next/act/reader.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "models/qwen4exp/next/calc/state.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/picture.hpp"
#include "next/calc/program.hpp"

#include <algorithm>
#include <chrono>
#include <numeric>

namespace basalt::qwen4exp {
using next::Failure;

namespace {
std::vector<uint64_t> blob_bytes(const Spec& s) {
    std::vector<uint64_t> bytes;
    for (const bk::cpu::NativeFmt& f : s.expert_fmt) bytes.push_back(f.bytes);
    return bytes;
}
}  // namespace

/// A group on its way through the layers.
struct Reader::Pass {
    const Card& c;
    const Job& job;
    const next::Stops& stops;
    const next::ReadGroup& g;
    const next::ReadGroup* after;   ///< the next one, or null
    bool whole;                     ///< the layers' experts are fed ahead of their routing
    float* waiting;                 ///< the chunks' streams between two layers (null: one chunk, on the card)
    std::vector<int> first_slice;   ///< [chunk] of the read's n-gram rows
    int64_t offset() const { return g.pos - job.pos; }
    ChunkAt at(size_t i) const {
        const next::Chunk& ch = g.chunks[i];
        return {ch.rows, g.pos + ch.row, ch.row, waiting != nullptr ? (int) (i & 1) : 0, next::stretches(g.pos + ch.row, ch.rows, stops)};
    }
};

Reader::Reader(next::Device& card, Experts& experts, Ngrams& ngrams, const Model& model)
    : card_(card), experts_(experts), model_(model), s_(model.spec()),
      stream_(card, experts.copier(), blob_bytes(s_), {kFill, kMain, kExpertsIn0, kExpertsUsed0, kExpertsUsed0 - kExpertsIn0}),
      waiting_(experts.source()), slices_(card, ngrams, s_.width, kNgramsIn0) {
    std::string err;
    if (!bk::row_blas_open(blas_, err)) throw Failure(err);
    mapped_ = next::Region::on_host(next::measure([&](next::Cursor& m) { (void) lay_read_exchange(s_, kMostReadRows, m); }), next::Host::Mapped,
                                    "cannot page-lock what a prompt's chunks exchange with the host");
    next::Cursor m{mapped_.at()};
    io_ = lay_read_exchange(s_, kMostReadRows, m);
}

Reader::~Reader() { bk::row_blas_close(blas_); }

void Reader::read(const Card& c, const Job& job, const next::Stops& stops, const next::ReadWatch& watch) {
    const auto t0 = std::chrono::steady_clock::now();
    const next::BlobCopier::Totals before = experts_.copier().totals();
    const ReadSizes sizes = this->sizes(job.rows);
    const std::vector<next::ReadGroup> groups = next::plan_read(job.pos, job.rows, {}, sizes.rows, sizes.chunks, sizes.group);
    const bool several = std::any_of(groups.begin(), groups.end(), [](const next::ReadGroup& g) { return g.chunks.size() > 1; });
    for (size_t i = 0; i < stops.at.size(); ++i) *past_in(s_, stops.to[i]) = past_after(job.past, job.tokens, stops.at[i] - job.pos);
    std::exception_ptr failed;
    try {
        float* const waiting = several ? static_cast<float*>(waiting_.open((uint64_t) (sizes.group * s_.hyper()) * 4)) : nullptr;
        experts_.begin_window();
        next::Cursor lent{experts_.tiers().lend_bytes(sizes.bytes())};
        stream_.open(lent.at, sizes.ring);
        ring_holds_ = sizes.holds(s_.max_blob);
        lent.at += sizes.ring;
        b_ = lay_read(s_, model_.settings(), sizes.rows, sizes.group, sizes.chunks > 1, lent);
        bk::row_blas_work(blas_, b_.blas.work, b_.blas.work_bytes);
        b_.blas = blas_;
        entry_of_.assign(s_.layers.size() * (size_t) s_.experts, -1), layer_end_.assign(s_.layers.size(), 0);
        routed_.assign(entry_of_.size(), 0);
        std::vector<Pass> passes;
        for (size_t i = 0; i < groups.size(); ++i)
            passes.push_back({c, job, stops, groups[i], i + 1 < groups.size() ? &groups[i + 1] : nullptr, groups[i].rows >= kWholeLayers, waiting, {}});
        open_ngrams(passes);
        for (const Pass& pass : passes) {
            const next::ReadGroup& g = pass.g;
            if (pass.offset() == 0 && pass.whole) feed_whole();
            if (!pass.whole) std::fill(entry_of_.begin(), entry_of_.end(), -1);
            run_group(pass, watch);
            if (watch.progress) watch.progress(g.pos + g.rows - job.pos);
        }
    } catch (...) {
        failed = std::current_exception();
    }
    try {   // the slots go back on every way out
        close();
    } catch (...) {
        if (!failed) failed = std::current_exception();
    }
    if (failed) std::rethrow_exception(failed);
    if (experts_.tiers().follows()) experts_.tiers().count_prompt(routed_, job.rows);
    const next::BlobCopier::Totals now = experts_.copier().totals();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt qwen4exp", "prompt: %lld rows in %.2f s (%.0f rows/s), %d a chunk, %d chunks a group; %.1f GiB of experts into the card, "
                      "%lld of them from RAM, %.2f s of that waiting for them", (long long) job.rows, s, (double) job.rows / std::max(s, 1e-9), sizes.rows, sizes.chunks,
                      (double) (now.bytes - before.bytes) / (double) next::kGiB, (long long) (now.warm - before.warm),
                      now.wait_s - before.wait_s);
}

void Reader::close() {
    stream_.close();
    slices_.close();
    card_.finish_all();
    waiting_.close();
    experts_.tiers().take_back();
}

// ---- the experts' way into the card

/// The experts of a layer that neither a slot nor the ring holds, behind `blobs`; the entry after them.
int64_t Reader::feed(int layer, const std::vector<int>& experts, std::vector<next::Blob>& blobs) {
    const int32_t* const slots = experts_.slots_of(layer);
    for (const int e : experts) {
        int64_t& entry = entry_of_[(size_t) layer * (size_t) s_.experts + (size_t) e];
        if (slots[e] >= 0 || entry >= 0) continue;
        entry = stream_.fed() + (int64_t) blobs.size();
        blobs.push_back({layer, e});
    }
    return layer_end_[(size_t) layer] = stream_.fed() + (int64_t) blobs.size();
}

void Reader::feed_whole() {
    std::fill(entry_of_.begin(), entry_of_.end(), -1);
    std::vector<int> all((size_t) s_.experts);
    std::iota(all.begin(), all.end(), 0);
    std::vector<next::Blob> blobs;
    for (int l = 0; l < (int) s_.layers.size(); ++l) (void) feed(l, all, blobs);
    stream_.feed(blobs);
}

// ---- a group

/// The n-gram rows of every group are read ahead, so that one's are on their way while the group before it computes.
void Reader::open_ngrams(std::vector<Pass>& passes) {
    std::vector<NgramSlice> slices;
    for (Pass& g : passes) {
        for (size_t i = 0; i < g.g.chunks.size(); ++i) {
            g.first_slice.push_back((int) slices.size());
            const ChunkAt at = g.at(i);
            for (const next::Stretch& x : at.stretches)
                for (int r = 0; r < x.rows; r += NgramSlices::kSliceRows)
                    slices.push_back({g.offset() + at.row + x.first + r, std::min(NgramSlices::kSliceRows, x.rows - r)});
        }
    }
    const Job& job = passes.front().job;
    slices_.open({job.tokens, job.tokens + job.rows}, job.past, std::move(slices));
}

void Reader::run_group(const Pass& g, const next::ReadWatch& watch) {
    const int32_t* const tokens = g.job.tokens + g.offset();
    const bool more = g.offset() + g.g.rows < g.job.rows;
    const ReadInputs in = read_inputs(s_, tokens, g.g.rows, more ? tokens[g.g.rows] : 0, g.g.pos);
    card_.upload(b_.tokens, in.tokens.data(), in.tokens.size() * 4);
    card_.upload(b_.step, in.step.data(), in.step.size() * 4);
    normed_ = false;
    for (int l = 0; l < (int) s_.layers.size(); ++l) {
        core::progress_beat();
        core::progress_tick();
        if (watch.stop && watch.stop()) throw Failure("qwen4exp: the read was stopped");
        for (size_t i = 0; i < g.g.chunks.size(); ++i) run_layer(g, l, i);
    }
    card_.finish(kMain);
}

void Reader::run_layer(const Pass& g, int layer, size_t chunk) {
    const ChunkAt at = g.at(chunk);
    float* const waits = g.waiting != nullptr ? g.waiting + at.row * s_.hyper() : nullptr;
    const bool last_layer = layer + 1 == (int) s_.layers.size();
    if (layer == 0) card_.run(embed_program(g.c, b_, at, next::overlays_in(g.job.pictures, at.pos, at.rows, s_.width)));
    else if (waits != nullptr) card_.run(rows_in_program(s_, b_, at, waits));
    if (s_.layers[(size_t) layer].ngram) run_ngrams(g, at, g.first_slice[chunk]);
    if (chunk == 0) card_.run(cache_rows_program(g.c, b_, layer, 0, g.g.pos, true));
    card_.run(mixer_program(g.c, b_, io_, at, layer, normed_));
    if (chunk + 1 == g.g.chunks.size()) card_.run(cache_rows_program(g.c, b_, layer, g.g.pos, g.g.pos + g.g.rows, false));
    run_experts(g, layer, at, chunk + 1 == g.g.chunks.size());
    normed_ = waits == nullptr && norms_next(model_.weights(), layer);
    card_.run(update_program(g.c, b_, at, layer, normed_));
    if (last_layer && g.job.last != nullptr) run_drafter(g, at);
    else if (!last_layer && waits != nullptr) card_.run(rows_out_program(s_, b_, at, waits));
    if (last_layer && chunk + 1 == g.g.chunks.size() && g.after != nullptr && g.after->rows >= kWholeLayers) feed_whole();
}

/// The chunk's n-gram rows from slice `i` on.
void Reader::run_ngrams(const Pass& g, const ChunkAt& at, int i) {
    for (const next::Stretch& x : at.stretches) {
        for (int r = 0; r < x.rows; r += NgramSlices::kSliceRows, ++i) {
            next::Program p = ngram_program(g.c, b_, at, x.first + r, std::min(NgramSlices::kSliceRows, x.rows - r), slices_.take(i));
            next::on(p, kMain).signal(slices_.event_of(i));
            card_.run(p);
            slices_.copied(i);
        }
        if (x.save != nullptr) card_.run(state_program(s_, g.c.state, x.save, true, kNgramPart));
    }
}

void Reader::run_experts(const Pass& g, int layer, const ChunkAt& at, bool last) {
    card_.reach(kRouted);
    const std::vector<ExpertRows> list = rows_by_expert(io_.ids, at.rows, s_.used, s_.experts, io_.pair_at, io_.row_of);
    if (list.empty()) throw Failure("qwen4exp: a chunk's routing names no expert");
    for (const ExpertRows& e : list) routed_[(size_t) layer * (size_t) s_.experts + (size_t) e.expert] += (uint32_t) e.count;
    if (!g.whole) {
        std::vector<int> routed;
        for (const ExpertRows& e : list) routed.push_back(e.expert);
        std::vector<next::Blob> blobs;
        (void) feed(layer, routed, blobs);
        stream_.feed(blobs);
    }
    const int64_t end = layer_end_[(size_t) layer];
    const bool in_order = last && (g.whole || g.g.chunks.size() == 1);   // each batch's entries come after the last one's
    const next::VramTier& tier = experts_.tiers().tier();
    const int32_t* const slots = experts_.slots_of(layer);
    std::vector<uint64_t> blobs;
    std::vector<int64_t> entries;   // [list]
    for (const ExpertRows& e : list) {
        const int64_t entry = entry_of_[(size_t) layer * (size_t) s_.experts + (size_t) e.expert];
        blobs.push_back(entry >= 0 ? stream_.address(entry) : (uint64_t) experts_.tiers().base() + tier.at[(size_t) slots[e.expert]]);
        entries.push_back(entry);
    }
    write_list(list, blobs, io_.first_pair, io_.blob_at);
    card_.run(order_program(s_, b_, io_, at.rows, (int) list.size()));
    for (const ExpertBatch& batch : expert_batches(list, entries, b_.batch_pairs, kExpertsTogether, ring_holds_)) {
        if (in_order && batch.from > 0) stream_.release(batch.from);   // (what no row asked for makes room for what it waits for)
        stream_.take(batch.upto);
        card_.run(batch_program(g.c, b_, layer, at.rows, list, batch, blobs));
        if (in_order && batch.upto > 0) stream_.release(batch.upto);
    }
    if (last) stream_.release(end);   // (and those no row asked for)
}

/// The rows a draft can attend to go into the drafter's cache, but the read's last: its next token is not known here.
void Reader::run_drafter(const Pass& g, const ChunkAt& at) {
    const int64_t end = g.job.pos + g.job.rows;
    int rows = at.rows;
    if (at.pos + at.rows == end) {
        next::Program p;
        next::on(p, kMain).copy(g.job.last, b_.streams[at.half] + (int64_t) --rows * s_.hyper(), (size_t) s_.hyper() * 4);
        card_.run(p);
    }
    const int first = (int) std::clamp<int64_t>(g.job.drafted_from - at.pos, 0, rows);
    if (first < rows) card_.run(draft_rows_program(g.c, b_, at, first, rows - first));
}

}  // namespace basalt::qwen4exp
