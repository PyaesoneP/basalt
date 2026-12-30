// src/models/qwen4exp/next/act/experts.cpp - see experts.hpp.
#include "models/qwen4exp/next/act/experts.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/system.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/calc/staging.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/calc/expert_split.hpp"
#include "next/calc/memory.hpp"
#include "next/data/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>

namespace basalt::qwen4exp {
using next::Failure;

namespace {
constexpr const char* kTag = "basalt qwen4exp";
constexpr int kAdmit = 16;            // experts a window without a profile admits at most, copied in while the next runs
constexpr int kDepth = 32;            // blobs read ahead of their copies to the card
constexpr uint64_t kRoomy = 8 * next::kGiB;
constexpr uint64_t kReadPast = 4096;  // bytes the experts' products may load past the last blob
constexpr std::chrono::milliseconds kAsk{2};
constexpr std::chrono::seconds kPatience{20};

std::atomic_ref<uint32_t> word(uint32_t* w) { return std::atomic_ref<uint32_t>(*w); }
std::atomic<const Exchange*> g_open{nullptr};   // the open engine's, for a process that ends in the middle of a window

void release(const Exchange& io) {
    for (uint32_t* const w : {io.ngram_in, io.done}) word(w).store(UINT32_MAX, std::memory_order_release);
    bk::wait_abort_release();
}
}  // namespace

Experts::Experts(next::Device& card, const Spec& spec, const Settings& set, const ExpertTables& tables, const Exchange& io,
                 const core::FileRange& blobs, next::ExpertStart start, const Weights& weights)
    : card_(card), spec_(spec), set_(set), t_(tables), io_(io), save_to_(std::move(start.save_to)) {
    const int layers = (int) spec.layers.size();
    std::string err;
    // the rows of a long prompt borrow a segment of the application cache, which holds experts between prompts
    if (start.direct_cache > 0) src_.set_direct_cache(start.direct_cache, (uint64_t) (std::min(set.read_group, set.context) * spec.hyper()) * 4);
    if (!src_.open(blobs, layers, spec.experts, err)) throw Failure(err);
    cpu_ = std::make_unique<next::CpuExperts>(src_, start.pool, set.rows);
    warm_ = std::make_unique<Warm>(cpu_->pool(), src_, spec, weights, set.rows);
    std::vector<uint64_t> bytes;
    for (int l = 0; l < layers; ++l) bytes.push_back(spec.blob_bytes(l));
    copier_ = std::make_unique<next::BlobCopier>(src_, bytes, kDepth);
    const next::TierModel model{kTag, layers, spec.experts, layers, bytes, kReadPast, kFill, kFilled};
    tiers_ = std::make_unique<next::ExpertTiers>(card, src_, *copier_, model, next::TierTables{t_.card, t_.ram, t_.slot}, std::move(start.ranking));
    tiers_->follow(set.follow);
    g_open = &io_;
    core::release_gpu_fn() = [](std::FILE*) {
        if (const Exchange* const open = g_open.load()) release(*open);
    };
    basalt::log::info(kTag, "experts: computed by the CPU pool (%d workers) from the pack%s", cpu_->pool().workers(),
                      start.direct_cache > 0 ? " through the application cache" : "");
}

Experts::~Experts() { g_open = nullptr; }

/// What stays free beside the RAM copy: more when nobody said how large it may be.
uint64_t Experts::headroom() const { return std::max(set_.ram_fits ? kRoomy : 0, core::plan_reserve(platform::ram_reserve())); }

uint64_t Experts::ram_copy() const {
    if (tiers_->ranking().empty()) return 0;
    const uint64_t room = tiers_->ram_room(headroom());
    if (set_.ram_fits) return room;
    if (set_.ram_budget > room)
        throw Failure(std::format("--resident-budget-gib: the RAM has room for {:.1f} GiB with {:.1f} GiB left free", (double) room / (double) next::kGiB,
                                  (double) headroom() / (double) next::kGiB));
    return set_.ram_budget;
}

void Experts::open_tier(const next::CacheRoom::Share& share) {
    const uint64_t room = tiers_->usable(share.room);
    const auto live = (int64_t) spec_.layers.size() * spec_.experts, most = set_.expert_slots > 0 ? std::min(set_.expert_slots, live) : live;
    std::vector<uint64_t> at;
    if (!tiers_->ranking().empty()) {
        std::vector<uint64_t> bytes;
        for (const bk::cpu::NativeFmt& f : spec_.expert_fmt) bytes.push_back(f.bytes);
        at = next::ranked_slots(tiers_->ranking(), bytes, spec_.experts, (int) bytes.size(), room, most);
    } else {
        at = next::even_slots(std::min(most, (int64_t) (room / next::round_up(spec_.max_blob, next::kAlign))), spec_.max_blob);
    }
    const auto slots = (int64_t) at.size() - 1;
    if (slots < std::min(set_.expert_slots, live))
        throw Failure("--expert-cache " + std::to_string(set_.expert_slots) + ": the card has room for " + std::to_string(slots) + " experts", true);
    tiers_->open(std::move(at), share.room - share.elastic);
    t_.slots = tiers_->base();
    card_.upload(t_.slot_at, tiers_->tier().at.data(), (size_t) slots * 8);
    const uint64_t budget = set_.ram_fits && !tiers_->ranking().empty() ? core::ResidentCopy::kResidentWhatFits : set_.ram_budget;
    const bool staged = budget > 0 && slots > 0 && tiers_->open_ram(budget, headroom());
    if (!staged) return void(t_.ram = nullptr);
    const std::vector<int32_t> shares = staged_shares(spec_);
    card_.upload(t_.share, shares.data(), shares.size() * 4);
    basalt::log::info(kTag, "staged experts: a part of a layer's experts in RAM, %d at most, is computed on the card", staging_slots(spec_));
}

// ---- a window

/// Returns once the card has written the layer's ring.
void Experts::await(int layer) const {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point t0 = Clock::now();
    Clock::time_point asked = t0;
    const auto rung = [&] { return word(io_.rung).load(std::memory_order_acquire) > (uint32_t) layer; };
    for (uint32_t spins = 1; !rung(); ++spins) {
        platform::cpu_relax();
        if ((spins & 1023u) != 0) continue;
        const Clock::time_point now = Clock::now();
        if (now - asked < kAsk) continue;
        asked = now;
        if (!card_.busy(kMain) && !rung()) throw Failure("the window ended before its layer " + std::to_string(layer));
        if (now - t0 > kPatience) throw Failure("the card did not reach the window's layer " + std::to_string(layer));
    }
}

void Experts::compute(int layer, int rows) {
    const bk::DmRing& ring = io_.rings[layer];
    const next::Routing r{ring.ids, rows, spec_.used, spec_.experts};
    const int pairs = rows * spec_.used;
    next::LayerSplit split;
    for (int i = 0; i < pairs; ++i) split.tier[i] = (next::Tier) ring.kind[i];
    if (set_.routes.leave_out()) leave_out(layer, r, ring.w, split);
    const float* const in = io_.inputs + (int64_t) layer * set_.rows * spec_.width;
    cpu_->compute(layer, spec_.expert_fmt[(size_t) layer], r, next::pool_jobs(r, split), in, spec_.width, io_.results);
    word(io_.done).store((uint32_t) layer + 1, std::memory_order_release);
    if (layer + 1 < (int) spec_.layers.size()) warm_->start(layer + 1, blocks_of_inputs(spec_, io_, set_.rows, layer), rows, slots_of(layer + 1));
    // the card goes on: the rest is for the counts
    card_pairs_ += std::count(split.tier, split.tier + pairs, next::Tier::Card);
    cpu_->count_staged(std::count(split.tier, split.tier + pairs, next::Tier::Staged));
    for (int i = 0; i < pairs; ++i)
        if (split.tier[i] != next::Tier::None) routed_.push_back(layer * spec_.experts + ring.ids[i]);
}

/// The pairs that the routing dropped, and those of light experts that would have to be read from the drive.
void Experts::leave_out(int layer, const next::Routing& r, const float* share, next::LayerSplit& split) {
    std::vector<int32_t> light = next::light_experts(r, split, share, set_.routes.least);
    std::erase_if(light, [&](int32_t e) { return src_.in_ram(layer, e); });
    for (int i = 0; i < r.rows * r.k; ++i) {
        if (r.ids[i] >= 0 && std::ranges::find(light, r.ids[i]) == light.end()) continue;
        split.tier[i] = next::Tier::None, ++left_out_;
        std::fill_n(io_.results + (int64_t) i * spec_.width, spec_.width, 0.f);
    }
}

void Experts::serve(int rows, const std::function<void(int)>& routed) {
    routed_.clear();
    for (int l = 0; l < (int) spec_.layers.size(); ++l) {
        core::progress_at("a window's experts, layer", l);
        await(l);
        routed(l);
        compute(l, rows);
    }
    warm_->stop();
    core::progress_tick();
    tiers_->count(routed_);
    if (tiers_->ranking().empty()) tiers_->admit(routed_, kAdmit);
}

void Experts::let_go() const { release(io_); }

next::ExpertCounts Experts::counts() const {
    next::ExpertCounts c = cpu_->counts();
    c.card = card_pairs_, c.none = left_out_, c.swapped = tiers_->swapped();
    return c;
}

void Experts::save_profile(const char* why) const {
    if (!save_to_.empty()) tiers_->save_profile(save_to_, why);
}

}  // namespace basalt::qwen4exp
