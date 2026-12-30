// src/models/mistral5/next/act/experts.cpp - see experts.hpp.
#include "models/mistral5/next/act/experts.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/system.hpp"
#include "models/mistral5/next/calc/memory.hpp"
#include "models/mistral5/next/calc/read.hpp"
#include "next/calc/expert_split.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace basalt::mistral5 {
namespace cpu = kernels::cpu;
using next::Failure;
using next::InSlot;
using next::Way;

namespace {
constexpr const char* kTag = "basalt mistral5";
constexpr int kAdmit = 16;      // experts a window without a profile admits at most, copied in while the next runs
constexpr int kDepth = 256;     // blobs read ahead: half a layer
constexpr int kFillDepth = 32;  // the same without a prompt path
// the CPU pool over distinct experts, RAM to the card, and a layer's fixed cost on each
constexpr next::StageRates kRates{85e3, 18e3, 15.0, 35.0};
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
}  // namespace

Experts::Experts(next::Device& card, const Spec& spec, const Settings& set, const ExpertTables& tables, ExpertsStart start)
    : card_(card), spec_(spec), set_(set), t_(tables), ranking_(std::move(start.ranking)), save_to_(std::move(start.save_to)) {
    const int layers = spec.expert_layers();
    std::string err;
    if (!cpu::expert_layout_load_text(start.layout, layers, spec.experts, err, spec.latent, spec.expert_ff, 0.f, spec.clamp))
        throw Failure(err);
    if (start.direct_cache > 0) src_.set_direct_cache(start.direct_cache);
    if (!src_.open(start.blobs, layers, spec.experts, err)) throw Failure(err);
    pool_ = std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(start.workers, start.affinity_given, start.affinity), start.affinity);
    copier_ = std::make_unique<next::BlobCopier>(src_, spec.blob_bytes, set.read_rows > 0 ? kDepth : kFillDepth);
    stride_ = (uint64_t) slot_stride(spec);
    tier_ = next::open_tier(layers, spec.experts, layers, 0, {}).tier;
    card_at_.assign(tier_.slot_of.size(), 0);
    heat_.assign(tier_.slot_of.size(), 0.0);
    no_share_.assign(kMoePairs + 1, 0);
    share_ = no_share_;
    log_ = next::Region::on_host((uint64_t) layers * kMoePairs * 4, next::Host::Pinned, "cannot page-lock the windows' log");
    acts_.resize(kRows);
    jobs_.resize(kMoePairs);
    publish();
    bell_ = std::make_unique<next::Bell>(next::BellWords{&t_.bell->ring, &t_.bell->ticket, &t_.bell->done, &t_.bell->abort},
                                         [this](int layer, int rows) { compute(layer, rows); });
    basalt::log::info(kTag, "experts: computed by the CPU pool (%d workers) from the pack%s", pool_->workers(),
                      start.direct_cache > 0 ? " through the application cache" : " (mapped)");
}

Experts::~Experts() {
    if (filler_.joinable()) filler_.join();
    copier_->stop();
}

// ---- the CPU's part of a layer, on the bell's thread

void Experts::compute(int layer, int rows) {
    const next::Routing r{t_.ids_out, rows, spec_.used, spec_.experts};
    const size_t base = (size_t) layer * (size_t) spec_.experts;
    const next::Residency at{card_at_.data() + base, ram_at_.empty() ? nullptr : ram_at_.data() + base};
    // one row stages nothing, as its program says
    const next::LayerSplit split = next::split_experts(r, at, (rows > 1 ? share_ : no_share_).data());
    const next::PoolJobs work = next::pool_jobs(r, split);
    const int64_t staged = std::count(split.tier, split.tier + rows * spec_.used, next::Tier::Staged);
    if (work.n_jobs == 0) {
        std::lock_guard<std::mutex> lk(counts_mu_);
        counts_.staged += staged;
        return;
    }
    const Clock::time_point t0 = Clock::now();
    const uint8_t* blobs[next::kMaxPairs];
    bool pending[next::kMaxPairs];
    src_.advise_cpu(layer, work.experts, work.n_experts);
    if (!src_.layer_blobs_start(layer, work.experts, work.n_experts, blobs, pending))
        throw Failure("layer " + std::to_string(layer) + ": an expert's bytes could not be read");
    for (int i = 0; i < work.n_experts; ++i)
        if (pending[i]) src_.blob_wait(i);
    const double read_ms = ms_since(t0);
    const Clock::time_point t1 = Clock::now();
    bool wanted[kRows] = {};
    for (int j = 0; j < work.n_jobs; ++j) {
        const next::PoolJobs::Job& from = work.jobs[j];
        cpu::ExpertJobMulti& job = jobs_[(size_t) j] = {};
        job.blob = blobs[from.expert];
        job.nt = from.rows;
        for (int i = 0; i < from.rows; ++i) {
            const int row = from.pair[i] / spec_.used;
            job.nact[i] = acts_[(size_t) row].bytes;
            job.out[i] = t_.pairs_in + (size_t) from.pair[i] * spec_.latent;
            wanted[row] = true;
        }
    }
    const cpu::NativeFmt& format = cpu::expert_layout().fmt[(size_t) layer];
    for (int row = 0; row < rows; ++row)
        if (wanted[row]) cpu::native_quant_act(format, t_.rows_out + (size_t) row * spec_.latent, acts_[(size_t) row].bytes);
    const int64_t faults0 = platform::process_use().hard_faults;
    pool_->start_split_multi_native(format, jobs_.data(), work.n_jobs);
    pool_->finish_split_multi_native();
    const int64_t faults = platform::process_use().hard_faults - faults0;
    const double pool_ms = ms_since(t1);
    std::lock_guard<std::mutex> lk(counts_mu_);
    counts_.staged += staged;
    counts_.cpu += work.pairs;
    counts_.read_ms += read_ms, counts_.pool_ms += pool_ms;
    ++counts_.visits;
    if (faults > 0) counts_.faults += faults, ++counts_.fault_visits, counts_.fault_pairs += work.pairs, counts_.fault_ms += pool_ms;
}

ExpertCounts Experts::counts() const {
    std::lock_guard<std::mutex> lk(counts_mu_);
    ExpertCounts c = counts_;
    c.card = card_pairs_;
    c.file_mb = (double) src_.file_read_bytes() / 1e6;
    c.file_blobs = src_.file_reads(), c.ram_blobs = src_.ram_reads();
    return c;
}

// ---- the tables, between windows

void Experts::publish() {
    card_at_ = next::addresses(tier_, (uint64_t) (slots_.valid() ? slots_.array(0) : nullptr), stride_);
    off_card_ = next::some_off(tier_);
    card_.upload(t_.card, card_at_.data(), card_at_.size() * 8);
}

// The experts the RAM copy holds where the card reads them, again when their places moved.
void Experts::publish_ram() {
    if (ram_at_.empty() || src_.places_generation() == places_) return;
    places_ = src_.places_generation();
    for (size_t i = 0; i < ram_at_.size(); ++i) {
        const auto at = (unsigned long long) src_.device_alias((int64_t) i / spec_.experts, (int64_t) i % spec_.experts);
        ram_at_[i] = at % 16 == 0 ? at : 0;
    }
    card_.upload(t_.ram, ram_at_.data(), ram_at_.size() * 8);
}

TierUse Experts::use() const { return {tier_.slots > 0, off_card_, !ram_at_.empty()}; }

void Experts::begin_window() {
    check();
    bell_->wake();
    publish_ram();
    land();
    learn();
}

void Experts::end_window(int rows, int drafts) {
    next::Program p;
    next::on(p, kMain).copy(log_.as(), t_.log, (size_t) tier_.live * kMoePairs * 4, Way::CardToHost);
    next::on(p, kMain).signal(kLogOut);
    card_.run(p);
    log_rows_ = rows, log_drafts_ = drafts;
}

// What the last window routed: counted, and without a profile its first experts get the free slots.
void Experts::learn() {
    if (log_rows_ == 0 && log_drafts_ == 0) return;
    card_.reach(kLogOut);
    const std::vector<int32_t> routed = routed_experts(spec_, tier_.live, log_.as<int32_t>(), log_rows_, log_drafts_);
    log_rows_ = log_drafts_ = 0;
    for (const int32_t i : routed) {
        heat_[(size_t) i] += 1.0;
        card_pairs_ += tier_.slot_of[(size_t) i] >= 0;
    }
    if (!ranking_.empty() || tier_.slots == 0) return;
    next::TierChange c = next::admit(std::move(tier_), routed, kAdmit);
    tier_ = std::move(c.tier);
    if (c.fill.empty()) return;
    filler_ = std::thread([this, list = std::move(c.fill)] {
        try {
            card_.use_here();
            fill(list);
        } catch (const std::exception& e) {
            fill_failed_ = e.what();
        }
    });
}

// The copies on their way are in: windows read them from now on.
void Experts::land() {
    if (tier_.filling.empty()) return;
    if (filler_.joinable()) filler_.join();
    if (!fill_failed_.empty()) throw Failure(fill_failed_);
    card_.reach(kFilled);
    tier_ = next::landed(std::move(tier_));
    publish();
}

void Experts::fill(const std::vector<InSlot>& list) {
    std::vector<next::Blob> blobs;
    for (const InSlot& p : list) blobs.push_back({p.layer, p.expert});
    constexpr size_t kAtOnce = 0xffff;   // the jobs a copier takes
    for (size_t at = 0; at < list.size(); at += kAtOnce) {
        const size_t n = std::min(kAtOnce, list.size() - at);
        copier_->start({blobs.begin() + (ptrdiff_t) at, blobs.begin() + (ptrdiff_t) (at + n)});
        for (size_t i = 0; i < n; ++i)
            copier_->copy((int) i, (uint64_t) slots_.array(0) + (uint64_t) list[at + i].slot * stride_, card_.stream(kFills));
        copier_->stop();
    }
    next::Program p;
    next::on(p, kFills).signal(kFilled);
    card_.run(p);
}

/// A change of the tier while no window runs, its experts copied in at once.
void Experts::change(next::TierChange c) {
    tier_ = std::move(c.tier);
    if (!c.fill.empty()) fill(c.fill);
    if (tier_.filling.empty()) return publish();
    land();
}

// ---- the tier's memory

void Experts::open_tier(const TierPlan& plan) {
    if (plan.slots <= 0) {
        basalt::log::warn(kTag, "no room on the card for a VRAM expert tier: every expert on the CPU");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    std::string err;
    // the slots that always stay are one mapping, each of the others its own
    if (!slots_.open({stride_}, plan.slots, 1, err, {(uint64_t) kReadPast}) || !slots_.map(plan.least, err)) throw Failure(err);
    slots_.set_extent_cells(1);
    if (!slots_.map(plan.slots, err)) throw Failure(err);
    const int live = spec_.moe_layers + (set_.drafts > 0 ? 1 : 0);
    next::TierChange c = next::open_tier(spec_.expert_layers(), spec_.experts, live, plan.slots, ranking_);
    const std::vector<InSlot> first = c.fill;
    change(std::move(c));
    if (!first.empty()) check_first_slot(first.front());
    basalt::log::info(kTag, "VRAM expert tier: %lld slots (%.2f GiB, %.1f%% of the experts), %s in %.0f ms; %lld slots at the "
                      "whole context", (long long) plan.slots, (double) plan.slots * (double) stride_ / (double) next::kGiB,
                      100.0 * (double) plan.slots / ((double) live * spec_.experts),
                      first.empty() ? "filled as the windows route (no profile)" : "filled from the profile", ms_since(t0),
                      (long long) plan.least);
    if (set_.ram_budget > 0) open_ram_copy();
}

// The slots' mapping reads back what was copied into it.
void Experts::check_first_slot(const InSlot& p) {
    std::vector<uint8_t> back((size_t) spec_.blob_bytes);
    next::check(cudaMemcpy(back.data(), slots_.array(0) + (uint64_t) p.slot * stride_, back.size(), cudaMemcpyDeviceToHost), "a slot's read");
    const uint8_t* const blob = src_.blob(p.layer, p.expert);
    if (blob == nullptr || std::memcmp(back.data(), blob, back.size()) != 0)
        throw Failure("the VRAM tier's first slot does not hold what was copied into it");
}

// The most used experts without a slot in page-locked RAM; the card stages some of a window's from there.
void Experts::open_ram_copy() {
    if (ranking_.empty()) {
        basalt::log::warn(kTag, "--resident-budget-gib needs an expert profile: no RAM expert tier");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    std::string err;
    core::ResidentCopy& ram = src_.ram();
    if (!ram.pin_cache_complement({tier_.slots, tier_.slot_of, true}, err, true, -1, platform::ram_reserve(), set_.ram_budget, &ranking_)) {
        basalt::log::warn(kTag, "no RAM expert tier (%s): the rest are read from the pack", err.c_str());
        return;
    }
    basalt::log::info(kTag, "RAM expert tier: %.2f GiB of experts in page-locked RAM (%.1f%%), read in %.1f s",
                      (double) ram.resident_bytes() / (double) next::kGiB,
                      100.0 * (double) ram.resident_bytes() / (double) src_.expert_bytes(), ms_since(t0) / 1000.0);
    if (t_.staging == nullptr) return;
    if (!src_.pcie_layer(0)) {
        basalt::log::warn(kTag, "no staged experts (the RAM copy is not mapped for the card)");
        return;
    }
    share_ = next::stage_share(kRates, (int64_t) spec_.blob_bytes, kMoePairs, staging_slots(spec_));
    card_.upload(t_.share, share_.data(), share_.size() * 4);
    card_.upload(t_.no_share, no_share_.data(), no_share_.size() * 4);
    ram_at_.assign(tier_.slot_of.size(), 0);
    places_ = ~0ull;   // read before the first window
    basalt::log::info(kTag, "staged experts: a window's last RAM misses, at most %d a layer, are computed on the card", staging_slots(spec_));
}

void Experts::resize(int64_t slots) {
    if (!slots_.valid() || slots == tier_.slots) return;
    land();
    std::string err;
    if (slots < tier_.slots) {
        change(next::resize(std::move(tier_), slots));   // out of the tables before their memory goes
        if (!slots_.unmap(slots, err)) throw Failure("the VRAM expert tier: " + err);
    } else {
        if (!slots_.map(slots, err)) basalt::log::warn(kTag, "the VRAM expert tier: %s", err.c_str());   // another program has it
        change(next::resize(std::move(tier_), std::min(slots, slots_.cells())));
    }
    card_.finish_all();
}

std::vector<unsigned long long> Experts::lend() {
    if (!can_lend()) throw Failure("the VRAM tier holds less than a layer of experts", true);
    land();
    tier_ = next::lend(std::move(tier_), spec_.experts);
    publish();
    std::vector<unsigned long long> at;
    for (int64_t s = tier_.slots - spec_.experts; s < tier_.slots; ++s) at.push_back((uint64_t) slots_.array(0) + (uint64_t) s * stride_);
    return at;
}

void Experts::take_back() {
    if (tier_.lent.empty()) return;
    card_.finish(kMain);   // the loan's last reads are done
    const Clock::time_point t0 = Clock::now();
    const size_t n = tier_.lent.size();
    change(next::take_back(std::move(tier_)));
    basalt::log::info(kTag, "borrowed slots: %zu experts read back in %.0f ms", n, ms_since(t0));
}

void Experts::save_profile(const char* why) const {
    if (save_to_.empty()) return;
    const next::Ranked ranked = core::rank_learned_profile(tier_.layers, tier_.experts, next::holds(tier_), heat_, ranking_);
    std::string err;
    if (core::write_expert_profile(save_to_, tier_.layers, tier_.experts, ranked, err))
        basalt::log::info(kTag, "expert profile saved to %s (%s)", save_to_.c_str(), why);
    else
        basalt::log::warn(kTag, "the expert profile was not saved: %s", err.c_str());
}

}  // namespace basalt::mistral5
