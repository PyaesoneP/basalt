// src/models/mistral5/next/act/session.cpp - see session.hpp.
#include "models/mistral5/next/act/session.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"
#include "next/calc/expert_counts.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/read_plan.hpp"

#include <algorithm>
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
}  // namespace

Session::Session(std::unique_ptr<Model> model, ExpertsStart start)
    : model_(std::move(model)), s_(model_->spec()), set_(model_->settings()),
      facts_{set_.context, (int) s_.vocab, (int) s_.width, set_.drafts + 1, {set_.drafts}, running_layout(s_, set_.drafts > 0).bytes(),
             set_.kv == KvFmt::Fp8 ? "kv=fp8" : "kv=int8", {}},
      card_({kStreamCount, kPart0 + expert_parts(s_), {kStage}}), draws_(card_, (int) s_.vocab, kRows),
      caches_(kTag, set_.context, kCacheSteps) {
    if (set_.vision) tower_ = std::make_unique<Tower>(card_, *model_);   // before the plan: cuBLAS takes some of the card
    const bool ranked = !start.options.ranking.empty();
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
    results_ = Region::on_host(2 * 4096, next::Host::Pinned, "cannot page-lock the drafts");
    drafted_ = results_.as<int32_t>(), drafted_lp_ = results_.as<float>() + 1024;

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
    std::vector<SdsaCache*> caches;
    for (SdsaCache& k : work_.state.caches) caches.push_back(&k);
    if (set_.drafts > 0) caches.push_back(&work_.state.draft_cache);
    if (splits_kv(set_)) {
        std::vector<uint64_t> row;
        for (const SdsaCache* k : caches) row.push_back(kv_row_bytes(k->fmt));
        caches_.open_in_ram(row, set_.kv_on_card);
    }
    caches_.open_on_card(std::vector<uint64_t>(caches.size(), kIdxRowBytes));
    for (size_t i = 0; i < caches.size(); ++i) {
        caches[i]->idx = caches_.on_card().array(i);
        if (caches_.in_ram().valid()) caches[i]->kv_host = caches_.in_ram().array(i);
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
    const next::CacheRoom::Share share = caches_.share_with(experts_->tiers(), set_.reserve);
    experts_->open_tier(share.room, share.elastic);
    if (reader_ && experts_->slots_in(share.room - share.elastic) < s_.experts) {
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

// ---- windows

void Session::settle_at(int64_t pos) {
    const next::Settling s = next::settle(c_, pos);
    if (s.what == next::Settling::Refused) throw Failure("mistral5: " + s.why);
    if (s.what == next::Settling::Reset) card_.run(reset_program(card()));
    if (s.what == next::Settling::Keep) card_.run(settle_program(card(), work_.window, work_.draft.s, c_.rows, s.kept, c_.pos > 0));
    c_ = next::settled(c_, pos);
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
    logged_ = 0;
    draws_.clear();
    c_ = {pos, rows, true};
}

const int32_t* Session::window(const int32_t* tokens, int rows, int64_t pos, const next::Drawing& d) {
    if (rows < 1 || rows > kRows) throw Failure("mistral5: a window of " + std::to_string(rows) + " rows");
    if (pos + rows > set_.context) throw Failure("mistral5: the window runs past the context", true);
    fit(pos, false);
    draws_.prepare(work_.state.logits, rows, d);
    forward(tokens, rows, pos, rows, {});
    const int32_t* const picks = draws_.draw();
    card_.finish(kMain);
    experts_->check();
    return picks;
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
        out.tokens.push_back(drafted_[j]), out.chance.push_back(std::exp(drafted_lp_[j]));
        if (worth(out.chance.data(), j, asked_)) continue;   // else no window holds this draft, nor a later one
        steps_saved_ += asked_ - 1 - j;
        break;
    }
    asked_ = launched_ = 0;
    return out;
}

// ---- prompts

void Session::read(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<Overlay>& pictures,
                   const next::Stops& stops, const next::ReadWatch& watch) {
    if (n < 1) return;
    if (pos + n > set_.context) throw Failure("mistral5: the prompt runs past the context", true);
    fit(pos + std::max(n, total), true);
    if (reader_ != nullptr && n >= kLayersFrom) {
        const std::vector<ReadGroup> groups = reader_->prepare(pos, n, stops.at);
        settle_at(pos);
        c_.known = false;
        reader_->read(card(), work_.draft.s, groups, tokens, pictures, stops.to, watch);
        c_ = {pos + n, 0, true};
        return experts_->check();
    }
    constexpr int64_t kReport = 8 * kRows;
    int64_t told = 0;
    for (const ReadGroup& g : next::plan_read(pos, n, stops.at, kRows, 1)) {
        forward(tokens + (g.pos - pos), (int) g.rows, g.pos, 0, pictures);
        const int64_t at = g.pos + g.rows - pos;
        if (const int stop = g.chunks.front().stop; stop >= 0) save_state(pos + at, stops.to[(size_t) stop]);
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
    c_ = {pos, 0, true};
}

void Session::borrow(uint64_t bytes, const std::function<void(uint8_t*)>& work) {
    const std::vector<unsigned long long> slots = experts_->lend();
    std::exception_ptr failed;
    const uint64_t lent = slots.size() * next::round_up(s_.blob_bytes, next::kAlign);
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
    const next::ExpertCounts n = experts_->counts();
    return {n.card, n.card + n.staged + n.cpu};
}

std::string Session::work_line() {
    const next::ExpertCounts now = experts_->counts(), was = std::exchange(told_, now);
    return work_text(now, was, std::exchange(steps_, 0), std::exchange(steps_saved_, 0));
}

}  // namespace basalt::mistral5
