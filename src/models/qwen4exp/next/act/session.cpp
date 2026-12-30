// src/models/qwen4exp/next/act/session.cpp - see session.hpp.
#include "models/qwen4exp/next/act/session.hpp"

#include "basalt/core/draft_cum.hpp"
#include "basalt/kernels/exl3_native.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"
#include "basalt/platform/compiler.hpp"
#include "models/qwen4exp/next/calc/draft.hpp"
#include "models/qwen4exp/next/calc/settings.hpp"
#include "models/qwen4exp/next/calc/staging.hpp"
#include "models/qwen4exp/next/calc/state.hpp"
#include "models/qwen4exp/next/calc/window.hpp"
#include "next/calc/expert_counts.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/parking.hpp"
#include "next/calc/picture.hpp"
#include "next/calc/program.hpp"
#include "next/calc/read_plan.hpp"
#include "next/calc/report.hpp"
#include "next/data/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <numeric>
#include <utility>

namespace basalt::qwen4exp {
using next::Failure;
using next::on;
using next::Program;
using next::Region;
using next::Way;

namespace {
constexpr const char* kTag = "basalt qwen4exp";
constexpr next::CacheSteps kCacheSteps{32768, 64, 16384};
constexpr int64_t kReachSlack = 64;   // positions a reply's first drafts may reach before the prompt's end's own
constexpr std::chrono::microseconds kCommitSoon{500};   // a commit launched before this has usually begun

/// The recorded programs by key.
enum class Kind : uint64_t { Window, Commit, LateCommit, CatchUp, FirstDraft, NextDraft };
uint64_t key(Kind kind, int n = 0, bool more = false) { return (uint64_t) kind << 32 | (uint64_t) n << 1 | (more ? 1 : 0); }

int card_blocks() {
    int n = 0;
    next::check(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, next::card_in_use()), "the card's size");
    return n;
}

std::atomic_ref<uint32_t> word(uint32_t* w) { return std::atomic_ref<uint32_t>(*w); }

template <class T>
void put(T* to, const std::vector<T>& from) { std::memcpy(to, from.data(), from.size() * sizeof(T)); }
}  // namespace

Session::Session(std::unique_ptr<Model> model, next::ExpertStart start)
    : model_(std::move(model)), s_(model_->spec()), set_(model_->settings()),
      facts_{set_.context, (int) s_.vocab, (int) s_.width, set_.rows, {set_.drafts, false, 1, true}, state_bytes(s_),
             "kv=" + std::string(kv_name(set_.kv)), {}},
      blocks_(card_blocks()), card_({kStreamCount, kEventCount, {kShared, kRing, kKeys, kValues, kIndex, kStage}, {}, true}),
      draws_(card_, (int) s_.vocab, set_.rows), ngrams_(model_->file(), set_.ngrams), caches_(kTag, set_.context, kCacheSteps) {
    facts_.parked_as = state_form(set_), facts_.index_step = attention_shapes(s_).idx_block, facts_.keep_every = set_.keep_every;
    facts_.steering = model_->steering();
    // what the kernels keep for themselves on the card, before the rest of it is shared out
    bk::rope_scaling_set(set_.rope);
    bk::fused_gr_check();
    bk::hc_fused_init();
    bk::wait_abort_init();
    for (int i = 0; i < kStreamCount; ++i) bk::exl3n::prepare(card_.stream(i));
    if (set_.tower) tower_ = std::make_unique<Tower>(model_->file().range("vision/mmproj"), (int) s_.width);
    lay_memory();
    open_caches();
    const next::PoolStart pool = start.pool;
    experts_ = std::make_unique<Experts>(card_, s_, set_, tables_, io_, model_->file().range("experts"), std::move(start), model_->weights());
    if (set_.read_ahead) open_ahead();
    if (const std::string why = read_refusal(s_, model_->weights()); why.empty()) reader_ = std::make_unique<Reader>(card_, *experts_, ngrams_, *model_);
    else if (set_.pictures) throw Failure("pictures are read in chunks, which this pack does not take: " + why, true);
    else basalt::log::warn(kTag, "prompts are read in windows: %s", why.c_str());
    fit(0, true);
    card_.finish_all();
    experts_->open_tier(caches_.share_with(experts_->tiers(), beside_tier(set_, experts_->ram_copy())));
    facts_.chosen = next::chosen_text(set_.ram_fits ? (double) experts_->tiers().ram_bytes() / (double) next::kGiB : -1, pool.affinity_given ? "" : "auto",
                                      pool.workers > 0 ? 0 : experts_->workers());
    // the more of the experts the CPU reads from RAM, the more a row costs
    facts_.drafts.caution = core::draft_cum_scale((float) ((double) experts_->tiers().ram_bytes() / (double) (s_.layers.size() * (size_t) s_.experts) / 1e6));
    if (reader_) least_tier_ = least_tier(s_, set_);
    ngrams_.stay_awake();
}

void Session::lay_memory() {
    const int staging = set_.ram_budget > 0 || set_.ram_fits ? staging_slots(s_) : 0;
    const auto lay = [&](next::Cursor& c) {
        work_ = lay_work(s_, set_, c);
        if (set_.read_ahead) guess_ = lay_ahead(s_, set_, c);
        tables_ = lay_tables(s_, set_, (int64_t) s_.layers.size() * s_.experts, staging, c);
    };
    region_ = Region::on_card(next::measure(lay), "out of device memory for the conversation");
    next::Cursor c{region_.at()};
    lay(c);
    mapped_ = Region::on_host(next::measure([&](next::Cursor& m) { lay_exchange(s_, set_, m); }), next::Host::Mapped,
                              "cannot page-lock what windows exchange with the CPU");
    std::memset(mapped_.as(), 0, mapped_.bytes());
    next::Cursor m{mapped_.at()};
    io_ = lay_exchange(s_, set_, m);

    Program zero;
    on(zero).fill(region_.as(), 0, region_.bytes());
    card_.run(zero);
    card_.finish(kMain);
    if (!bk::gdn_commit_lazy_none(work_.records.claims)) throw Failure("the commits' counters could not be set");
    std::vector<int32_t> pages((size_t) (work_.state.cells / attention_shapes(s_).page_size));
    std::iota(pages.begin(), pages.end(), 0);
    card_.upload(const_cast<int32_t*>(work_.state.pages), pages.data(), pages.size() * 4);
    bk::mrope_table_set(work_.state.places);   // (recorded programs keep the address)
    place({});
}

/// The caches' address ranges; fit() puts memory behind them. The rotary table's pages come filled.
void Session::open_caches() {
    const bk::QsaShapes a = attention_shapes(s_);
    const GrowingArrays g = cache_arrays(s_, set_);
    caches_.open(g.page, g.on_card, a.page_size, g.past);
    const int64_t cells = work_.state.cells;
    std::vector<uint8_t> table[2];
    for (std::vector<uint8_t>& t : table) t.resize((size_t) (cells * (a.n_rot / 2)) * sizeof(float));
    bk::build_rope_table((int) a.n_rot, set_.rope, (int) cells, reinterpret_cast<float*>(table[0].data()), reinterpret_cast<float*>(table[1].data()));
    std::vector<uint8_t*> at;
    for (size_t i = 0; i < g.page.size(); ++i) at.push_back(caches_.arrays().array(i));
    for (size_t i = 0; i < 2; ++i) caches_.arrays().set_contents(g.page.size() - 2 + i, std::move(table[i]));
    work_.state = bind_caches(std::move(work_.state), set_, at);
    bk::rope_table_set(work_.state.cos, work_.state.sin, (int) cells, set_.rope);
}

void Session::open_ahead() {
    AheadModel m{(int) s_.layers.size(), s_.experts, s_.used, {}, {}};
    m.program = [this](int layer, int rows, float* scores) { return ahead_program(card(), work_.window, guess_, layer, rows, scores); };
    m.held = [this](int layer, int expert) { return experts_->tiers().tier().slot_of[(size_t) layer * (size_t) s_.experts + (size_t) expert] >= 0; };
    ahead_ = std::make_unique<Ahead>(card_, experts_->source(), std::move(m), set_.rows);
}

Session::~Session() {
    ahead_.reset();
    try {
        card_.finish_all();
    } catch (const std::exception& e) {
        basalt::log::warn(kTag, "at the end: %s", e.what());
    }
}

// ---- from window to window

void Session::settle_at(int64_t pos) {
    const next::Settling s = next::settle(c_, pos);
    if (s.what == next::Settling::Refused) throw Failure("qwen4exp: " + s.why);
    if (s.what == next::Settling::Keep) commit(s.kept);
    if (s.what == next::Settling::Reset) {
        finish_commit();
        card_.run(reset_program(card()));
        past_ = kNoPast, behind_ = {};
    }
    c_ = next::settled(c_, pos);
}

/// The first `kept` rows of the last window into the state, on the way while the caller goes on.
void Session::commit(int kept) {
    put(io_.commit, commit_words(kept, c_.pos, set_.rows, ++commits_));
    std::atomic_thread_fence(std::memory_order_seq_cst);
    card_.play(key(Kind::Commit), [&] { return commit_program(card()); }, {kCommit});
    Program p;
    on(p, kCommit).signal(kCommitted);
    card_.run(p);
    (void) card_.busy(kCommit);
    late_ = true;
    past_ = past_after(past_, last_.data(), kept);
    if (set_.drafts > 0) behind_ = {c_.pos, {last_.begin() + 1, last_.begin() + kept}, kept};
}

/// A window takes up the last commit in its first step, once the card has begun it: else it follows it.
void Session::follow_commit() {
    const auto until = std::chrono::steady_clock::now() + kCommitSoon;
    while (word(io_.begun).load(std::memory_order_acquire) != (uint32_t) commits_) {
        if (std::chrono::steady_clock::now() < until) {
            platform::cpu_relax();
            continue;
        }
        Program p;
        on(p).wait(kCommitted);
        return card_.run(p);
    }
}

/// The state is whole, for who reads or replaces it.
void Session::finish_commit() {
    if (late_) card_.play(key(Kind::LateCommit), [&] { return late_commit_program(card()); }, {kCommit});
    late_ = false;
    card_.finish(kCommit);
}

/// The rows behind go into the drafter's cache; `next` is the token after the last of them.
void Session::catch_up(int32_t next) {
    if (behind_.rows == 0) return;
    behind_.after.push_back(next);
    const std::vector<int32_t> in = draft_inputs(s_, set_, behind_.after, behind_.pos);
    card_.upload(work_.draft.io, in.data(), in.size() * 4);
    card_.play(key(Kind::CatchUp, behind_.rows), [&] { return catch_up_program(card(), work_.draft, work_.window.streams, behind_.rows); });
    behind_ = {};
}

// ---- windows

next::Drawn Session::forward(const std::vector<int32_t>& tokens, int64_t pos, bool drawn) {
    settle_at(pos);
    catch_up(tokens[0]);
    c_.known = false;
    next::Drawn picks;
    try {
        if (ahead_) ahead_->open((int) tokens.size());
        picks = launch(tokens, pos, drawn);
        experts_->serve((int) tokens.size(), [&](int layer) { if (ahead_) ahead_->look(layer); });
        if (ahead_) ahead_->close();
        card_.finish(kMain);
    } catch (const std::exception& e) {
        experts_->let_go();
        throw Failure(std::string("qwen4exp: ") + e.what());
    }
    if (const unsigned long long code = bk::wait_abort_code(); code != 0) throw Failure("qwen4exp: a wait on the card gave up: " + bk::wait_abort_text(code));
    last_ = tokens;
    c_ = {pos, (int) tokens.size(), true};
    return picks;
}

/// The window on its way with all it needs but the CPU's experts.
next::Drawn Session::launch(const std::vector<int32_t>& tokens, int64_t pos, bool drawn) {
    std::vector<int32_t> rotary(tokens.size());
    std::iota(rotary.begin(), rotary.end(), (int32_t) pos);
    const WindowInputs in = window_inputs(s_, set_.rows, tokens, pos, rotary);
    put(io_.tokens, in.tokens), put(io_.step, in.step), put(io_.pos, in.pos);
    for (uint32_t* const w : {io_.rung, io_.done, io_.ngram_in}) word(w).store(0, std::memory_order_relaxed);
    ngrams_.start(tokens, past_);
    experts_->begin_window();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    follow_commit();
    const int rows = (int) tokens.size();
    card_.play(key(Kind::Window, rows), [&] { return window_program(card(), work_.window, rows); }, {kMain, true});
    late_ = false;   // the window does them
    const next::Drawn picks = drawn ? draws_.draw() : next::Drawn{};
    (void) card_.busy(kMain);
    ngrams_.finish(io_.ngram);
    word(io_.ngram_in).store(1, std::memory_order_release);
    return picks;
}

next::Drawn Session::window(const int32_t* tokens, int rows, int64_t pos, const next::Drawing& d) {
    if (rows < 1 || rows > set_.rows) throw Failure("qwen4exp: a window of " + std::to_string(rows) + " rows", true);
    if (pos + rows > set_.context) throw Failure("qwen4exp: the window runs past the context", true);
    fit(pos + rows, false);
    next::Drawing at = d;
    at.how.counter = (uint64_t) pos;   // a seed's draws go by the place in the text
    draws_.prepare(work_.window.logits, rows, at);
    return forward({tokens, tokens + rows}, pos, true);
}

void Session::read(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<next::Overlay>& pictures,
                   const next::Stops& stops, const next::ReadWatch& watch) {
    place(pictures);
    if (n < 1) return;
    if (pos + n > set_.context) throw Failure("qwen4exp: the prompt runs past the context", true);
    fit(pos + std::max(n, total), true);
    draws_.clear();
    const bool seen = !next::overlays_in(pictures, pos, n, (int) s_.width).empty(), chunks = reader_ && reader_->sizes(n).rows > 0;
    if (seen && !chunks) throw Failure("the card has too few expert slots to read a picture in", true);
    if (chunks && (seen || n > set_.short_read)) return read_layers(tokens, n, pos, total, pictures, stops, watch);
    for (const next::ReadGroup& g : next::plan_read(pos, n, stops.at, set_.rows, 1)) {
        const int64_t first = g.pos - pos, read = first + g.rows;
        forward({tokens + first, tokens + read}, g.pos, false);
        if (const int stop = g.chunks.front().stop; stop >= 0) save_state(pos + read, stops.to[(size_t) stop]);
        if (watch.stop && watch.stop()) throw Failure("qwen4exp: the read was stopped");
        if (watch.progress) watch.progress(read);
    }
}

void Session::read_layers(const int32_t* tokens, int64_t n, int64_t pos, int64_t total, const std::vector<next::Overlay>& pictures,
                          const next::Stops& stops, const next::ReadWatch& watch) {
    settle_at(pos);
    finish_commit();
    catch_up(tokens[0]);
    c_.known = false;
    Reader::Job job{tokens, n, pos, pos + std::max(n, total) - set_.draft_reach - kReachSlack, past_, set_.drafts > 0 ? work_.window.streams : nullptr, pictures};
    reader_->read(card(), job, stops, watch);
    past_ = past_after(past_, tokens, n);
    if (set_.drafts > 0) behind_ = {pos + n - 1, {}, 1};
    last_.clear();
    c_ = {pos + n, 0, true};
}

void Session::copy_rows(const std::vector<next::RowCopy>& list, bool out) {
    Program p;
    for (const next::RowCopy& c : next::cut_at(caches_.arrays().seams(), list)) out ? on(p).copy(c.ram, c.cache, c.bytes, Way::CardToHost) : on(p).copy(c.cache, c.ram, c.bytes, Way::HostToCard);
    card_.run(p);
    card_.finish(kMain);
}

// ---- pictures

/// The positions of a conversation with these pictures.
void Session::place(const std::vector<next::Overlay>& pictures) {
    if (!set_.pictures) return;
    std::vector<int32_t> places = places_of(pictures, work_.state.cells);
    if (places == places_) return;
    card_.finish_all();
    card_.upload(work_.state.places, places.data(), places.size() * 4);
    places_ = std::move(places);
}

std::vector<next::Picture> Session::encode(const std::vector<Patches>& all) {
    std::vector<next::Picture> out;
    experts_->tiers().lend_to(tower_->room(most_tokens(all)), [&](uint8_t* memory) { out = tower_->encode(all, memory); });
    return out;
}

std::vector<next::Picture> Session::encode(const std::vector<next::ImageFile>& files) {
    if (!tower_) throw Failure("this engine was started without --vision", true);
    std::vector<Patches> all;
    for (const next::ImageFile& f : files) all.push_back(open_picture(f));
    return encode(all);
}

next::Film Session::encode_video(const std::string& path, const vision::VideoOptions& ask) {
    if (!tower_) throw Failure("this engine was started without --vision", true);
    vision::VideoOptions how = ask;
    how.group_tokens = vision::Geometry{}.max_tokens;
    how.gpu = next::card_in_use(), how.cuda_context = vision::current_context();
    vision::Video film;
    std::string err;
    bool read = false;
    const uint64_t least = next::Device::least_free(), wanted = (uint64_t) std::max<int64_t>(vision::video_nvdec_bytes(path), 0);
    caches_.with_free(least + wanted, [&] {
        const uint64_t free = next::Device::free_bytes();
        how.gpu_spare = (int64_t) (free - std::min(free, least));
        read = vision::read_video(path, how, film, err);
    });
    if (!read) throw Failure(err, true);
    basalt::log::info(kTag, "video: %d frames of %dx%d as %dx%d, decoded in %.0f ms (%s)", (int) film.indices.size(), film.src_w, film.src_h,
                      film.canvas.w, film.canvas.h, film.ms_total, film.decoder.c_str());
    return {encode(patches_of(film)), vision::group_times(film.indices, film.fps)};
}

// ---- the drafter

void Session::draft_step(int step) {
    const bool more = step + 1 < asked_;
    if (step == 0) {
        card_.play(key(Kind::FirstDraft, behind_.rows, more),
                   [&] { return first_draft_program(card(), work_.draft, work_.window.streams, behind_.rows, more); });
        behind_ = {};
    } else {
        card_.play(key(Kind::NextDraft, step, more), [&] { return next_draft_program(card(), work_.draft, step, more); });
    }
    (void) card_.busy(kMain);
    launched_ = step + 1;
    ++steps_;
}

void Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    asked_ = launched_ = 0;
    n = std::min(n, set_.drafts);
    if (n < 1 || pos < 1 || pos + n > set_.context) return;
    settle_at(pos);
    ngrams_.ahead(anchor, past_);
    if (behind_.rows == 0) return;   // the state came from a checkpoint, without the last row's streams
    asked_ = n;
    behind_.after.push_back(anchor);
    const std::vector<int32_t> in = draft_inputs(s_, set_, behind_.after, behind_.pos);
    card_.upload(work_.draft.io, in.data(), in.size() * 4);
    draft_past_ = past_after(past_, &anchor, 1);
    draft_step(0);
}

next::Drafts Session::draft_end(const std::function<bool(const float*, int, int)>& worth) {
    next::Drafts out;
    for (int j = 0; j < asked_; ++j) {
        if (j >= launched_) draft_step(j);
        card_.finish(kMain);
        const int32_t token = io_.drafted[j];
        out.tokens.push_back(token), out.chance.push_back(io_.draft_chances[j]);
        if (!worth(out.chance.data(), j, asked_)) {   // no window holds this draft, nor a later one
            steps_saved_ += asked_ - 1 - j;
            break;
        }
        ngrams_.ahead(token, draft_past_);
        draft_past_ = past_after(draft_past_, &token, 1);
    }
    asked_ = launched_ = 0;
    return out;
}

// ---- the running state

void Session::save_state(int64_t pos, uint8_t* to) {
    settle_at(pos);
    finish_commit();
    card_.run(state_program(s_, work_.state, to, true));
    *past_in(s_, to) = past_;
    card_.finish(kMain);
}

void Session::load_state(int64_t pos, const uint8_t* from) {
    finish_commit();
    auto* const at = const_cast<uint8_t*>(from);
    card_.run(state_program(s_, work_.state, at, false));
    card_.finish(kMain);
    past_ = *past_in(s_, at), behind_ = {};
    c_ = {pos, 0, true};
}

next::ExpertUse Session::expert_use() const {
    const next::ExpertCounts n = experts_->counts();
    return {n.card, n.card + n.staged + n.cpu};
}

void Session::steer(bool on) {
    if (model_->steering().empty() || on == bk::cvec_enabled()) return;
    finish_commit();
    card_.finish_all();
    bk::cvec_set_enabled(on);
}

void Session::leave_free(uint64_t bytes) {
    finish_commit();
    card_.finish_all();
    caches_.leave_free(bytes, least_tier_);
}

void Session::sleep() {
    finish_commit();
    card_.finish_all();
    caches_.sleep();
}

std::string Session::work_line() {
    const next::ExpertCounts now = experts_->counts(), was = std::exchange(told_, now);
    return next::work_text(now, was, std::exchange(steps_, 0), std::exchange(steps_saved_, 0));
}

}  // namespace basalt::qwen4exp
