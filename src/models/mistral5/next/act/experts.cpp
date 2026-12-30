// src/models/mistral5/next/act/experts.cpp - see experts.hpp.
#include "models/mistral5/next/act/experts.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"
#include "models/mistral5/next/calc/memory.hpp"
#include "next/calc/expert_split.hpp"

#include <algorithm>

namespace basalt::mistral5 {
namespace cpu = kernels::cpu;
using next::Failure;

namespace {
constexpr const char* kTag = "basalt mistral5";
constexpr int kAdmit = 16;      // experts a window without a profile admits at most, copied in while the next runs
constexpr int kDepth = 256;     // blobs read ahead: half a layer
constexpr int kFillDepth = 32;  // the same without a prompt path
// the CPU pool over distinct experts, RAM to the card, and a layer's fixed cost on each
constexpr next::StageRates kRates{85e3, 18e3, 15.0, 35.0};
}  // namespace

Experts::Experts(next::Device& card, const Spec& spec, const Settings& set, const ExpertTables& tables, ExpertsStart start)
    : card_(card), spec_(spec), set_(set), t_(tables), save_to_(std::move(start.options.save_to)) {
    const int layers = spec.expert_layers();
    std::string err;
    if (!cpu::expert_layout_load_text(start.layout, layers, spec.experts, err, spec.latent, spec.expert_ff, 0.f, spec.clamp))
        throw Failure(err);
    if (start.options.direct_cache > 0) src_.set_direct_cache(start.options.direct_cache);
    if (!src_.open(start.blobs, layers, spec.experts, err)) throw Failure(err);
    cpu_ = std::make_unique<next::CpuExperts>(src_, start.options.pool, kRows);
    const std::vector<uint64_t> bytes((size_t) layers, spec.blob_bytes);
    copier_ = std::make_unique<next::BlobCopier>(src_, bytes, set.read_rows > 0 ? kDepth : kFillDepth);
    const next::TierModel model{kTag, layers, spec.experts, spec.moe_layers + (set.drafts > 0 ? 1 : 0), bytes, (uint64_t) kReadPast, kFills, kFilled};
    tiers_ = std::make_unique<next::ExpertTiers>(card, src_, *copier_, model, next::TierTables{t_.card, t_.ram, nullptr}, std::move(start.options.ranking));
    share_ = no_share_ = std::vector<int32_t>(kMoePairs + 1, 0);
    log_ = next::Region::on_host((uint64_t) layers * kMoePairs * 4, next::Host::Pinned, "cannot page-lock the windows' log");
    bell_ = std::make_unique<next::Bell>(next::BellWords{&t_.bell->ring, &t_.bell->ticket, &t_.bell->done, &t_.bell->abort},
                                         [this](int layer, int rows) { compute(layer, rows); });
    basalt::log::info(kTag, "experts: computed by the CPU pool (%d workers) from the pack%s", cpu_->pool().workers(),
                      start.options.direct_cache > 0 ? " through the application cache" : " (mapped)");
}

// The CPU's part of a layer, on the bell's thread.
void Experts::compute(int layer, int rows) {
    const next::Routing r{t_.ids_out, rows, spec_.used, spec_.experts};
    const size_t base = (size_t) layer * (size_t) spec_.experts;
    const std::vector<unsigned long long>& ram = tiers_->ram_at();
    const next::Residency at{tiers_->card_at().data() + base, ram.empty() ? nullptr : ram.data() + base};
    // one row stages nothing, as its program says
    const next::LayerSplit split = next::split_experts(r, at, (rows > 1 ? share_ : no_share_).data());
    cpu_->count_staged(std::count(split.tier, split.tier + rows * spec_.used, next::Tier::Staged));
    cpu_->compute(layer, cpu::expert_layout().fmt[(size_t) layer], r, next::pool_jobs(r, split), t_.rows_out, spec_.latent, t_.pairs_in);
}

next::ExpertCounts Experts::counts() const {
    next::ExpertCounts c = cpu_->counts();
    c.card = card_pairs_;
    return c;
}

// ---- between windows

void Experts::begin_window() {
    check();
    bell_->wake();
    tiers_->settle();
    learn();
}

void Experts::end_window(int rows, int drafts) {
    next::Program p;
    next::on(p, kMain).copy(log_.as(), t_.log, (size_t) tiers_->tier().live * kMoePairs * 4, next::Way::CardToHost);
    next::on(p, kMain).signal(kLogOut);
    card_.run(p);
    log_rows_ = rows, log_drafts_ = drafts;
}

// What the last window routed: counted, and without a profile its first experts get the free slots.
void Experts::learn() {
    if (log_rows_ == 0 && log_drafts_ == 0) return;
    card_.reach(kLogOut);
    const next::VramTier& tier = tiers_->tier();
    const std::vector<int32_t> routed = routed_experts(spec_, tier.live, log_.as<int32_t>(), log_rows_, log_drafts_);
    log_rows_ = log_drafts_ = 0;
    card_pairs_ += std::count_if(routed.begin(), routed.end(), [&](int32_t i) { return tier.slot_of[(size_t) i] >= 0; });
    tiers_->count(routed);
    if (tiers_->ranking().empty()) tiers_->admit(routed, kAdmit);
}

// ---- the tiers

void Experts::open_tier(uint64_t room, uint64_t elastic) {
    tiers_->open(next::even_slots(tier_slots(spec_, set_, tiers_->usable(room)), spec_.blob_bytes), room - std::min(room, elastic));
    if (set_.ram_budget == 0 || tiers_->slots() == 0 || !tiers_->open_ram(set_.ram_budget, platform::ram_reserve())) return;
    share_ = next::stage_share(kRates, (int64_t) spec_.blob_bytes, kMoePairs, staging_slots(spec_));
    card_.upload(t_.share, share_.data(), share_.size() * 4);
    card_.upload(t_.no_share, no_share_.data(), no_share_.size() * 4);
    basalt::log::info(kTag, "staged experts: a window's last RAM misses, at most %d a layer, are computed on the card", staging_slots(spec_));
}

void Experts::take_back() {
    card_.finish(kMain);   // the loan's last reads are done
    tiers_->take_back();
}

void Experts::save_profile(const char* why) const {
    if (!save_to_.empty()) tiers_->save_profile(save_to_, why);
}

}  // namespace basalt::mistral5
