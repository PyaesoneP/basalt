// src/models/mistral5/next/act/session.cpp - see session.hpp.
#include "models/mistral5/next/act/session.hpp"

#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>

namespace basalt::mistral5 {
namespace bk = kernels;
using next::Failure;
using next::on;
using next::Program;
using next::Region;
using next::Way;

namespace {
constexpr const char* kTag = "basalt mistral5";
constexpr int64_t kLayersFrom = 256;   // a read's rows from which copying whole layers of experts beats windows
constexpr int64_t kStep = 65536;       // a mapping of the caches' ranges
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

Session::Session(std::unique_ptr<Model> model, ExpertsStart start)
    : model_(std::move(model)), s_(model_->spec()), set_(model_->settings()),
      facts_{set_.context, (int) s_.vocab, (int) s_.width, set_.drafts + 1, running_layout(s_, set_.drafts > 0).bytes(),
             set_.kv == KvFmt::Fp8 ? "kv=fp8" : "kv=int8"},
      card_(kStreamCount, kPart0 + expert_parts(s_), {kStage}) {
    if (set_.vision) tower_ = std::make_unique<Tower>(card_, *model_);   // before the plan: cuBLAS takes some of the card
    const bool ranked = !start.ranking.empty();
    const MemoryPlan plan = plan_memory(s_, model_->weights(), set_, ranked, next::Device::free_bytes());
    if (!plan.refusal.empty()) throw Failure(plan.refusal, true);

    const auto lay = [&](next::Cursor& c) {
        work_ = lay_work(s_, model_->weights(), set_, c);
        tables_ = lay_tables(s_, plan.staging_slots, c);
    };
    region_ = Region::on_card(next::measure(lay), "out of device memory for the conversation");
    next::Cursor c{region_.at()};
    lay(c);
    mapped_ = Region::on_host(next::measure([&](next::Cursor& m) { lay_exchange(s_, tables_, m); }), next::Host::Mapped,
                              "cannot page-lock the experts' exchange");
    std::memset(mapped_.as(), 0, mapped_.bytes());
    next::Cursor m{mapped_.at()};
    lay_exchange(s_, tables_, m);
    results_ = Region::on_host(3 * 4096, next::Host::Pinned, "cannot page-lock the picks");
    picks_ = results_.as<int32_t>(), drafted_ = picks_ + 1024, drafted_lp_ = results_.as<float>() + 2048;

    // a key the indexer scores is always written before it is read; the zeros keep a stray read finite
    Program zero;
    on(zero).fill(region_.as(), 0, region_.bytes());
    card_.run(zero);
    std::vector<int32_t> bounds, blocks;
    dense_bounds(std::max(kRows, set_.read_rows), bounds, blocks);
    card_.upload(work_.state.bounds, bounds.data(), bounds.size() * 4);
    card_.upload(work_.state.blocks, blocks.data(), blocks.size() * 4);

    open_caches();
    experts_ = std::make_unique<Experts>(card_, s_, set_, tables_, std::move(start));
    fit(0, true);
    open_reader(plan);
    open_tier();
}

/// The caches' address ranges; fit() puts memory behind them.
void Session::open_caches() {
    std::string err;
    std::vector<SdsaCache*> caches;
    for (SdsaCache& k : work_.state.caches) caches.push_back(&k);
    if (set_.drafts > 0) caches.push_back(&work_.state.draft_cache);
    if (splits_kv(set_)) {
        std::vector<uint64_t> row;
        for (const SdsaCache* k : caches) row.push_back(kv_row_bytes(k->fmt));
        if (!rows_.open(row, set_.context - set_.kv_on_card, 1, err, {}, core::vmm::Backing::Host)) throw Failure(err);
        rows_.set_extent_cells(kStep);
    }
    if (!keys_.open(std::vector<uint64_t>(caches.size(), kIdxRowBytes), set_.context, 1, err)) throw Failure(err);
    keys_.set_extent_cells(kStep);
    for (size_t i = 0; i < caches.size(); ++i) {
        caches[i]->idx = keys_.array(i);
        if (rows_.valid()) caches[i]->kv_host = rows_.array(i);
    }
}

void Session::open_reader(const MemoryPlan& plan) {
    if (plan.read != ReadPlace::None) {
        reader_ = std::make_unique<Reader>(card_, *experts_, *model_, plan);
        basalt::log::info(kTag, "prompts: chunks of %d rows (%.0f MiB%s), layer by layer in groups of up to %lld rows", set_.read_rows,
                          (double) plan.read_bytes / (double) next::kMiB,
                          plan.read == ReadPlace::InHead ? " in the head's memory through a read, the head read back after it" : "",
                          (long long) std::max<int64_t>(set_.read_rows, set_.read_group));
    } else if (set_.read_rows > 0) {
        basalt::log::warn(kTag, "no room on the card for prompt chunks and a layer of experts: prompts read in windows");
    }
}

/// The VRAM tier in what is left of the card; its last slots go to the indexer's keys as they grow.
void Session::open_tier() {
    card_.finish_all();
    const uint64_t free = next::Device::free_bytes();
    tier_room_ = free - std::min(free, set_.reserve);
    keys_open_ = keys_.mapped_bytes();
    granule_ = core::vmm::granularity();
    const TierPlan tier = plan_tier(s_, set_, tier_room_, keys_.grow_bytes(set_.context), granule_);
    experts_->open_tier(tier);
    if (reader_ && tier.least < s_.experts) {
        reader_.reset();
        basalt::log::warn(kTag, "the VRAM tier holds less than a layer of experts: prompts read in windows");
    }
}

Session::~Session() {
    try {
        card_.finish_all();
    } catch (const std::exception& e) {
        basalt::log::warn(kTag, "at the end: %s", e.what());
    }
}

// ---- the caches' memory

void Session::back(int64_t cells, bool grow) {
    std::string err;
    const auto ok = [&](bool done) {
        if (!done) throw Failure(err);
    };
    const auto rows = [&] {
        const int64_t in_ram = std::max<int64_t>(0, cells - set_.kv_on_card);
        if (rows_.valid()) ok(grow ? rows_.map(in_ram, err) : rows_.unmap(in_ram, err));
    };
    const auto keys = [&] { ok(grow ? keys_.map(cells, err) : keys_.unmap(cells, err)); };
    const auto slots = [&] {   // no tier yet: the first step, before it opens
        if (tier_room_ == 0) return;
        const uint64_t more = keys_.bytes_for(cells) - std::min(keys_open_, keys_.bytes_for(cells));
        experts_->resize(plan_tier(s_, set_, tier_room_, more, granule_).least);
    };
    // the keys and the tier share one room: the one that shrinks goes first
    if (grow) rows(), slots(), keys();
    else keys(), slots(), rows();
}

void Session::fit(int64_t pos, bool shrink) {
    const int64_t want = cells_for(pos, set_.context), had = c_.cells;
    if (want == had || (want < had && !shrink)) return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string what = "mistral5: room for " + std::to_string(want) + " positions: ";
    try {
        back(want, want > had);
    } catch (const std::exception& e) {
        if (want < had || had == 0) throw Failure(what + e.what());
        try {
            back(had, false);
        } catch (const std::exception& again) {
            throw Failure(what + e.what() + "; then " + again.what());
        }
        throw Failure(what + e.what(), true);   // the conversation keeps what it had
    }
    c_.cells = want;
    if (had > 0)
        basalt::log::info(kTag, "caches backed for %lld positions (%lld before) in %.0f ms: %.2f GiB of rows in RAM, %.0f MiB of "
                          "indexer keys, %lld expert slots", (long long) want, (long long) had, ms_since(t0),
                          (double) rows_.mapped_bytes() / (double) next::kGiB, (double) keys_.mapped_bytes() / (double) next::kMiB,
                          (long long) experts_->slots());
}

// ---- windows

void Session::settle_at(int64_t pos) {
    const Settling s = settle(c_, pos);
    if (s.what == Settling::Refused) throw Failure("mistral5: " + s.why);
    if (s.what == Settling::Reset) card_.run(reset_program(card()));
    if (s.what == Settling::Keep) card_.run(settle_program(card(), work_.window, work_.draft.s, c_.rows, s.kept, c_.pos > 0));
    c_ = settled(c_, pos);
}

void Session::forward(const int32_t* tokens, int rows, int64_t pos, int heads, const std::vector<Overlay>& pictures) {
    settle_at(pos);
    c_.known = false;
    if (heads > 0) model_->head_back(card_);
    experts_->begin_window();
    int32_t in[io_stride(kRows)] = {};
    call_inputs(tokens, rows, pos, kRows, in);
    card_.upload(work_.window.tokens, in, sizeof in);
    const int64_t keys = keys_bound(pos + rows - 1, set_.context);
    const std::vector<Overlay> seen = overlays_in(pictures, pos, rows, s_.width);
    const auto build = [&] { return window_program(card(), work_.window, rows, heads, keys, seen); };
    if (seen.empty()) card_.play(window_key(rows, heads, keys, experts_->use().off_card), build);
    else card_.run(build());
    experts_->end_window(rows, logged_);
    logged_ = 0, heads_ = heads;
    c_ = {pos, rows, true, c_.cells};
}

const int32_t* Session::draw(int rows, const next::Drawing& d) {
    how_ = d.how;
    how_.logit_bias = biased_ ? work_.state.bias : nullptr;
    const int past = d.history != nullptr ? how_.penalty_last_n : 0;
    if (past == 0) how_.penalty_last_n = 0;
    const size_t bytes = (size_t) rows * (size_t) past * 4;
    if (history_.bytes() < bytes) {
        card_.finish(kMain);
        history_ = Region::on_card((uint64_t) kRows * (uint64_t) past * 4, "out of device memory for the sampling history");
    }
    if (bytes > 0) card_.upload(history_.as(), d.history, bytes);
    Program p;
    on(p).launch<&bk::sample_tokens>(work_.state.logits, rows, s_.vocab, past > 0 ? history_.as<int32_t>() : nullptr, past, how_,
                                     work_.state.picks);
    on(p).copy(picks_, work_.state.picks, (size_t) rows * 4, Way::CardToHost);
    card_.run(p);
    return picks_;
}

const int32_t* Session::window(const int32_t* tokens, int rows, int64_t pos, const next::Drawing& d) {
    if (rows < 1 || rows > kRows) throw Failure("mistral5: a window of " + std::to_string(rows) + " rows");
    if (pos + rows > set_.context) throw Failure("mistral5: the window runs past the context", true);
    fit(pos, false);
    forward(tokens, rows, pos, rows, {});
    const int32_t* const picks = draw(rows, d);
    card_.finish(kMain);
    experts_->check();
    return picks;
}

void Session::set_bias(const float* bias) {
    biased_ = bias != nullptr;
    if (biased_) card_.upload(work_.state.bias, bias, (size_t) s_.vocab * 4);
}

void Session::require_head(int row, int n) const {
    if (row < 0 || n < 1 || row + n > heads_) throw Failure("mistral5: the last window has no such row");
}

int32_t Session::draw_again(int row, const float* bias) {
    require_head(row, 1);
    bk::SamplerParams how = how_;
    if (bias != nullptr) {
        card_.upload(work_.state.redraw_bias, bias, (size_t) s_.vocab * 4);
        how.logit_bias = work_.state.redraw_bias;
    }
    how.counter += (uint64_t) row;
    const int past = how.penalty_last_n;
    Program p;
    on(p).launch<&bk::sample_tokens>(work_.state.logits + (int64_t) row * s_.vocab, 1, s_.vocab,
                                     past > 0 ? history_.as<int32_t>() + (int64_t) row * past : nullptr, past, how,
                                     work_.state.picks + kRows);
    on(p).copy(picks_ + kRows, work_.state.picks + kRows, 4, Way::CardToHost);
    card_.run(p);
    card_.finish(kMain);
    return picks_[kRows];
}

std::vector<float> Session::logprobs(int row, const std::vector<int32_t>& picks, int top) {
    const int n = (int) picks.size();
    require_head(row, n);
    std::vector<float> out((size_t) n * bk::kLogprobStride);
    card_.upload(work_.state.picks + kRows, picks.data(), picks.size() * 4);
    Program p;
    on(p).launch<&bk::row_logprobs>(work_.state.logits + (int64_t) row * s_.vocab, n, s_.vocab, work_.state.picks + kRows, top,
                                    work_.state.logprobs, work_.state.logprob_scratch);
    on(p).copy(out.data(), work_.state.logprobs, out.size() * 4, Way::CardToHost);
    card_.run(p);
    card_.finish(kMain);
    return out;
}

std::vector<float> Session::logits(int row) {
    require_head(row, 1);
    std::vector<float> out((size_t) s_.vocab);
    Program p;
    on(p).copy(out.data(), work_.state.logits + (int64_t) row * s_.vocab, out.size() * 4, Way::CardToHost);
    card_.run(p);
    card_.finish(kMain);
    return out;
}

// ---- the drafter

void Session::draft_step(int step) {
    const DraftState& d = work_.draft;
    card_.play(draft_key(step, experts_->use().off_card), [&] { return draft_program(card(), d, step, set_.context); });
    Program p;
    on(p).copy(drafted_ + step, d.tokens + step + 1, 4, Way::CardToHost);
    on(p).copy(drafted_lp_ + step, d.logprobs + (int64_t) step * bk::kLogprobStride, 4, Way::CardToHost);
    card_.run(p);
    launched_ = step + 1, logged_ = std::max(logged_, step + 1);
    ++steps_;
}

void Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    asked_ = launched_ = 0;
    n = std::min(n, set_.drafts);
    if (n < 1 || pos < 1 || pos + n > set_.context) return;
    settle_at(pos);
    model_->head_back(card_);
    const std::vector<int32_t> in = draft_inputs(anchor, pos);
    card_.upload(work_.draft.pos, in.data(), in.size() * 4);
    Program p;
    on(p).copy(work_.draft.state, work_.state.last, (size_t) s_.width * 4);
    card_.run(p);
    experts_->begin_window();
    draft_step(0);
    asked_ = n;
}

next::Drafts Session::draft_end(const std::function<bool(const float*, int, int)>& worth) {
    next::Drafts out;
    for (int j = 0; j < asked_; ++j) {
        if (j >= launched_) draft_step(j);
        card_.finish(kMain);
        experts_->check();
        out.chance.push_back(std::exp(drafted_lp_[j]));
        if (!worth(out.chance.data(), j, asked_)) {   // this draft goes unverified, and so would every later one
            steps_saved_ += asked_ - 1 - j;
            break;
        }
        out.tokens.push_back(drafted_[j]);
    }
    asked_ = launched_ = 0;
    return out;
}

// ---- prompts

bool Session::reads_layers(int64_t n) const { return reader_ != nullptr && n >= kLayersFrom; }

void Session::read(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<Overlay>& pictures,
                   const next::Stops& stops, const next::ReadWatch& watch) {
    if (n < 1) return;
    if (pos + n > set_.context) throw Failure("mistral5: the prompt runs past the context", true);
    fit(pos + std::max(n, total), true);
    if (reads_layers(n)) {
        const std::vector<ReadGroup> groups = reader_->prepare(pos, n, stops.at);
        settle_at(pos);
        c_.known = false;
        reader_->read(card(), work_.draft.s, groups, tokens, pictures, stops.to, watch);
        c_ = {pos + n, 0, true, c_.cells};
        return experts_->check();
    }
    constexpr int64_t kReport = 8 * kRows;
    int64_t told = 0;
    for (int64_t at = 0; at < n;) {
        const int rows = (int) std::min<int64_t>(kRows, n - at);
        forward(tokens + at, rows, pos + at, 0, pictures);
        at += rows;
        if (watch.stop && watch.stop()) {
            card_.finish(kMain);
            throw Failure("mistral5: the read was stopped");
        }
        if (at < n && at - told < kReport) continue;
        card_.finish(kMain);
        experts_->check();
        if (watch.progress) watch.progress(at);
        told = at;
    }
}

// ---- the running state

void Session::save_state(int64_t pos, uint8_t* to) {
    settle_at(pos);
    card_.run(state_program(card(), to, set_.drafts > 0, true));
}

void Session::load_state(int64_t pos, const uint8_t* from) {
    card_.run(state_program(card(), const_cast<uint8_t*>(from), set_.drafts > 0, false));
    card_.finish(kMain);
    c_ = {pos, 0, true, c_.cells};
}

void Session::finish_save() { card_.finish(kMain); }

void Session::borrow(uint64_t bytes, const std::function<void(uint8_t*)>& work) {
    const std::vector<unsigned long long> slots = experts_->lend();
    std::exception_ptr failed;
    const uint64_t lent = slots.size() * (uint64_t) slot_stride(s_);
    try {
        if (bytes > lent)
            throw Failure("a picture's encode needs " + std::to_string(bytes / next::kMiB) + " MiB of the card, the expert tier lends " +
                          std::to_string(lent / next::kMiB), true);
        card_.finish(kMain);
        work((uint8_t*) slots.front());
    } catch (...) {
        failed = std::current_exception();
        card_.finish_all();   // nothing writes the slots once they are the experts' again
    }
    experts_->take_back();
    if (failed) std::rethrow_exception(failed);
}

std::vector<next::Picture> Session::encode(const std::vector<next::ImageFile>& files) {
    if (!tower_) throw Failure("this engine was started without --vision", true);
    std::vector<vision::Image> pictures;
    uint64_t room = 0;
    for (const next::ImageFile& f : files) {
        pictures.push_back(open_picture(f));
        room = std::max(room, tower_->room(pictures.back()));
    }
    std::vector<next::Picture> out;
    borrow(room, [&](uint8_t* memory) {
        for (const vision::Image& p : pictures) out.push_back(tower_->encode(p, memory));
    });
    return out;
}

next::ExpertUse Session::expert_use() const {
    const ExpertCounts n = experts_->counts();
    return {n.card, n.card + n.staged + n.cpu};
}

std::string Session::work_line() {
    const ExpertCounts now = experts_->counts(), was = std::exchange(told_, now);
    const int64_t card = now.card - was.card, staged = now.staged - was.staged, cpu = now.cpu - was.cpu;
    char line[400];
    std::snprintf(line, sizeof line, "expert pairs: %lld on the card, %lld staged, %lld on the CPU (%.1f%% on the card); the CPU "
                  "waited %.0f ms on blobs and computed %.0f ms in %lld visits, %lld of them read %lld pages from the drive; "
                  "drafter steps %lld (%lld saved)", (long long) card, (long long) staged, (long long) cpu,
                  100.0 * (double) (card + staged) / (double) std::max<int64_t>(card + staged + cpu, 1), now.read_ms - was.read_ms,
                  now.pool_ms - was.pool_ms, (long long) (now.visits - was.visits), (long long) (now.fault_visits - was.fault_visits),
                  (long long) (now.faults - was.faults), (long long) std::exchange(steps_, 0), (long long) std::exchange(steps_saved_, 0));
    return line;
}

}  // namespace basalt::mistral5
