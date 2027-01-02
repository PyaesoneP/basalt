// src/next/act/expert_tiers.cpp - see expert_tiers.hpp.
#include "next/act/expert_tiers.hpp"

#include "basalt/core/expert_tier_plans.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/program.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <utility>

namespace basalt::next {

namespace {
constexpr uint64_t kRerankBytes = kGiB;   // copied within RAM before a request at most
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
double gib(uint64_t bytes) { return (double) bytes / (double) kGiB; }
}  // namespace

ExpertTiers::ExpertTiers(Device& card, core::FileExpertSource& src, BlobCopier& copier, TierModel model, const TierTables& tables, Ranked ranking)
    : card_(card), src_(src), copier_(copier), m_(std::move(model)), t_(tables), ranking_(std::move(ranking)),
      tier_(open_tier(m_.layers, m_.experts, m_.live, even_slots(0, 0), {}).tier), granule_(core::vmm::granularity()),
      heat_(tier_.slot_of.size(), 0.0), recent_(tier_.slot_of.size(), 0.f),
      places_in_ranking_(places_in(ranking_, m_.layers, m_.experts)) {
    platform::watch_resident_ram(src_.ram().complement_ready(), src_.ram().resident_bytes(), src_.app_cache_on());
    publish();
}

ExpertTiers::~ExpertTiers() {
    if (filler_.joinable()) filler_.join();
    copier_.stop();
}

// ---- the tables

void ExpertTiers::publish() {
    card_at_ = addresses(tier_, (uint64_t) base());
    off_card_ = some_off(tier_);
    card_.upload(t_.card, card_at_.data(), card_at_.size() * 8);
    if (t_.slot != nullptr) card_.upload(t_.slot, tier_.slot_of.data(), tier_.slot_of.size() * 4);
}

void ExpertTiers::publish_ram() {
    if (ram_at_.empty() || src_.places_generation() == places_) return;
    places_ = src_.places_generation();
    for (size_t i = 0; i < ram_at_.size(); ++i) {
        const auto at = (unsigned long long) src_.device_alias((int64_t) i / m_.experts, (int64_t) i % m_.experts);
        ram_at_[i] = at % 16 == 0 ? at : 0;
    }
    card_.upload(t_.ram, ram_at_.data(), ram_at_.size() * 8);
}

void ExpertTiers::settle() {
    const bool came = !coming_.empty();
    land();
    if (follows() && !came) swap_on();   // (a window sees what a round brought before the next one counts)
    publish_ram();
}

// ---- what is in the slots

/// The copies on their way are in: windows read them from now on.
void ExpertTiers::land() {
    if (tier_.filling.empty()) return;
    if (filler_.joinable()) filler_.join();
    if (!fill_failed_.empty()) throw Failure(fill_failed_);
    card_.reach(m_.filled);
    tier_ = landed(std::move(tier_));
    publish();
    for (const Leaves& l : coming_)   // (one that needed no place leaves the other its copy, for when its slot is lent)
        if (l.to_ram) (void) src_.ram().spare_release(l.swap.in.layer, l.swap.in.expert);
    coming_.clear();
}

/// No copy is on its way, and none is about to be.
void ExpertTiers::stand_still() {
    land();
    if (leaving_.empty()) return;
    card_.reach(m_.filled);
    for (const Leaves& l : leaving_)
        if (l.to_ram) src_.ram().spare_return(l.swap.out.layer, l.place);
    leaving_.clear();
}

// ---- swaps

/// A round goes a step a window, so that where an expert is depends on the windows alone: the experts that go are copied
/// out while windows still read them; those that come are copied into their slots; windows read these there.
void ExpertTiers::swap_on() {
    if (!leaving_.empty()) {
        card_.reach(m_.filled);
        std::vector<Swap> swaps;
        for (const Leaves& l : leaving_) {
            if (l.to_ram && !src_.ram().spare_land(l.swap.out.layer, l.swap.out.expert, l.place)) throw Failure("an expert that left the card has no place in RAM");
            swaps.push_back(l.swap);
        }
        coming_ = std::exchange(leaving_, {});
        TierChange c = next::swap(std::move(tier_), swaps);
        tier_ = std::move(c.tier);
        publish();
        swapped_ += (int64_t) coming_.size();
        return fill_beside(std::move(c.fill));
    }
    if (++windows_ % following_.every != 0) return;
    const SwapRound round = choose_swaps(tier_, m_.layer_bytes, recent_, places_in_ranking_, following_.most, more_swaps_);
    more_swaps_ = round.more;
    for (float& r : recent_) r *= following_.keep;
    if (round.swaps.empty()) return;
    Program p;
    for (const Swap& s : round.swaps) {
        Leaves l{s};
        const core::ResidentCopy& ram = src_.ram();
        l.to_ram = ram.complement_ready() && ram.has_resident(s.in.layer, s.in.expert) && !ram.has_resident(s.out.layer, s.out.expert);
        if (l.to_ram) {
            uint8_t* const place = src_.ram().spare_take(s.out.layer, l.place);
            if (place == nullptr) continue;   // a later round's
            on(p, m_.fills).copy(place, base() + tier_.at[(size_t) s.out.slot], m_.layer_bytes[(size_t) s.out.layer], Way::CardToHost);
        }
        leaving_.push_back(l);
    }
    on(p, m_.fills).signal(m_.filled);
    card_.run(p);
}

// ---- copies into slots

void ExpertTiers::start_reading(const std::vector<InSlot>& list) {
    std::vector<Blob> blobs;
    for (const InSlot& p : list) blobs.push_back({p.layer, p.expert});
    copier_.start(blobs);
}

void ExpertTiers::copy_in(const std::vector<InSlot>& list) {
    for (size_t i = 0; i < list.size(); ++i) copier_.copy((int) i, (uint64_t) base() + tier_.at[(size_t) list[i].slot], card_.stream(m_.fills));
    copier_.stop();
    Program p;
    on(p, m_.fills).signal(m_.filled);
    card_.run(p);
}

/// A change of the tier while no window runs, its experts copied in at once.
void ExpertTiers::change(TierChange c) {
    tier_ = std::move(c.tier);
    constexpr size_t kAtOnce = 0xffff;   // the jobs a copier takes
    for (size_t at = 0; at < c.fill.size(); at += kAtOnce) {
        const std::vector<InSlot> part(c.fill.begin() + (ptrdiff_t) at, c.fill.begin() + (ptrdiff_t) std::min(at + kAtOnce, c.fill.size()));
        start_reading(part);
        copy_in(part);
    }
    if (tier_.filling.empty()) return publish();
    land();
}

void ExpertTiers::admit(const std::vector<int32_t>& routed, int most) {
    if (tier_.slots == 0 || filler_.joinable()) return;
    TierChange c = next::admit(std::move(tier_), routed, most);
    tier_ = std::move(c.tier);
    if (!c.fill.empty()) fill_beside(std::move(c.fill));
}

/// The same while windows run: they read these experts there after the next settle().
void ExpertTiers::fill_beside(std::vector<InSlot> experts) {
    start_reading(experts);
    filler_ = std::thread([this, list = std::move(experts)] {
        try {
            card_.use_here();
            copy_in(list);
        } catch (const std::exception& e) {
            fill_failed_ = e.what();
        }
    });
}

void ExpertTiers::count(const std::vector<int32_t>& routed) {
    for (const int32_t i : routed) heat_[(size_t) i] += 1.0, recent_[(size_t) i] += 1.f;
}

std::vector<unsigned long long> ExpertTiers::lend(int n) {
    if (tier_.slots < n) throw Failure("the VRAM tier holds less than a layer of experts", true);
    stand_still();
    tier_ = next::lend(std::move(tier_), n);
    publish();
    std::vector<unsigned long long> at;
    for (int64_t s = tier_.slots - n; s < tier_.slots; ++s) at.push_back((uint64_t) base() + tier_.at[(size_t) s]);
    return at;
}

uint64_t ExpertTiers::lend_bytes(uint64_t bytes) {
    if (slot_bytes() < bytes + kAlign)
        throw Failure("this needs " + std::to_string(bytes / kMiB) + " MiB of the card, the VRAM expert tier has " + std::to_string(slot_bytes() / kMiB), true);
    return round_up(lend((int) slots_from_end(tier_, bytes + kAlign)).front(), kAlign);
}

void ExpertTiers::take_back() {
    if (tier_.lent.empty()) return;
    const Clock::time_point t0 = Clock::now();
    const size_t n = tier_.lent.size();
    change(next::take_back(std::move(tier_)));
    basalt::log::info(m_.tag, "borrowed slots: %zu experts read back in %.0f ms", n, ms_since(t0));
}

void ExpertTiers::lend_to(uint64_t bytes, const std::function<void(uint8_t*)>& work) {
    auto* const at = (uint8_t*) lend_bytes(bytes);
    std::exception_ptr failed;
    try {
        card_.finish_all();
        work(at);
    } catch (...) {
        failed = std::current_exception();
        card_.finish_all();   // nothing writes the slots once they are the experts' again
    }
    take_back();
    if (failed) std::rethrow_exception(failed);
}

// ---- the slots' memory

uint64_t ExpertTiers::usable(uint64_t room) const { return slot_room(room, granule_, m_.read_past); }

void ExpertTiers::open(std::vector<uint64_t> at, uint64_t always) {
    if (at.size() < 2) {
        basalt::log::warn(m_.tag, "no room on the card for a VRAM expert tier: every expert on the CPU");
        return;
    }
    const Clock::time_point t0 = Clock::now();
    const int64_t least = slots_within(at, usable(always));
    const auto pages = [&](int64_t slots) { return (int64_t) (round_up(at[(size_t) slots] + m_.read_past, granule_) / granule_); };
    std::string err;
    if (!slots_.open({granule_}, pages((int64_t) at.size() - 1), 1, err)) throw Failure(err);
    slots_.set_extent_cells(1);   // each page a mapping of its own, for only whole ones are given back
    if (!slots_.map(slots_.max_cells(), err)) throw Failure(err);
    TierChange c = open_tier(m_.layers, m_.experts, m_.live, std::move(at), ranking_);
    const std::vector<InSlot> first = c.fill;
    change(std::move(c));
    if (!first.empty()) check_first_slot(first.front());
    basalt::log::info(m_.tag, "VRAM expert tier: %lld slots (%.2f GiB, %.1f%% of the experts), %s in %.0f ms; %lld slots at the whole context",
                      (long long) tier_.slots, gib(tier_.at.back()), 100.0 * (double) tier_.slots / ((double) m_.live * m_.experts),
                      first.empty() ? "filled as the windows route (no profile)" : "filled from the profile", ms_since(t0), (long long) least);
}

/// The slots' mapping reads back what was copied into it.
void ExpertTiers::check_first_slot(const InSlot& p) {
    std::vector<uint8_t> back(m_.layer_bytes[(size_t) p.layer]);
    check(cudaMemcpy(back.data(), base() + tier_.at[(size_t) p.slot], back.size(), cudaMemcpyDeviceToHost), "a slot's read");
    const uint8_t* const blob = src_.blob(p.layer, p.expert);
    if (blob == nullptr || std::memcmp(back.data(), blob, back.size()) != 0)
        throw Failure("the VRAM tier's first slot does not hold what was copied into it");
}

void ExpertTiers::resize(uint64_t room) {
    if (!slots_.valid()) return;
    int64_t slots = slots_within(tier_.at, usable(room));
    if (slots == tier_.slots) return;
    stand_still();
    const auto pages = [&](int64_t n) { return n == 0 ? 0 : (int64_t) (round_up(tier_.at[(size_t) n] + m_.read_past, granule_) / granule_); };
    std::string err;
    if (slots < tier_.slots) {
        change(next::resize(std::move(tier_), slots));   // out of the tables before their memory goes
        if (!slots_.unmap(pages(slots), err)) throw Failure("the VRAM expert tier: " + err);
    } else {
        if (!slots_.map(pages(slots), err)) {   // another program has the memory
            basalt::log::warn(m_.tag, "the VRAM expert tier: %s", err.c_str());
            slots = std::max(tier_.slots, slots_within(tier_.at, usable((uint64_t) slots_.cells() * granule_)));
        }
        change(next::resize(std::move(tier_), slots));
    }
    card_.finish_all();
}

// ---- the RAM copy

uint64_t ExpertTiers::ram_room(uint64_t headroom) const {
    const uint64_t avail = platform::available_memory(), all = src_.expert_bytes();
    const core::FileCache file{*std::max_element(m_.layer_bytes.begin(), m_.layer_bytes.end()) * (uint64_t) m_.experts, 0, src_.app_cache_on()};
    return std::min(all, core::ram_tier_room(avail, headroom + core::file_cache_keep(avail, headroom, true, all, file), true));
}

bool ExpertTiers::open_ram(uint64_t budget, uint64_t headroom) {
    core::ResidentCopy& ram = src_.ram();
    platform::watch_resident_ram(ram.complement_ready(), ram.resident_bytes(), src_.app_cache_on());
    if (ranking_.empty()) {
        basalt::log::warn(m_.tag, "--resident-budget-gib needs an expert profile: no RAM expert tier");
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    std::string err;
    if (follows()) ram.set_spares(following_.most * kMoreSwaps);
    core::CardExperts held{tier_.slots, tier_.slot_of, true, {}};
    for (int64_t s = 0; s < tier_.slots; ++s) held.at.push_back(base() + tier_.at[(size_t) s]);
    // (RAM with room to spare keeps the experts of slots that are lent too)
    core::LoadPlan reads;
    const auto abort = [&] {
        ram.abort_cache_complement();
        platform::watch_resident_ram(false, 0, src_.app_cache_on());
    };
    bool opened = ram.plan_cache_complement(reads, held, err, true, first_lent(tier_), headroom, budget, &ranking_);
    if (!opened) {
        abort();
    } else {
        // The plan has allocated and sized the copy; its reads and pinning happen in the loader.
        platform::watch_resident_ram(ram.complement_ready(), ram.resident_bytes(), src_.app_cache_on());
        core::Loader loader;
        opened = loader.run(reads, err);
        if (opened) opened = ram.finish_complement(loader.unbuffered(), err);
        if (!opened) abort();
    }
    if (!opened) {
        basalt::log::warn(m_.tag, "no RAM expert tier (%s): the rest are read from the pack", err.c_str());
        return false;
    }
    platform::watch_resident_ram(ram.complement_ready(), ram.resident_bytes(), src_.app_cache_on());
    basalt::log::info(m_.tag, "RAM expert tier: %.2f GiB of experts in page-locked RAM (%.1f%%), read in %.1f s", gib(ram.resident_bytes()),
                      100.0 * (double) ram.resident_bytes() / (double) src_.expert_bytes(), ms_since(t0) / 1000.0);
    if (t_.ram == nullptr) return false;
    if (!src_.pcie_layer(0)) {
        basalt::log::warn(m_.tag, "no staged experts (the RAM copy is not mapped for the card)");
        return false;
    }
    ram_at_.assign(tier_.slot_of.size(), 0);
    places_ = ~0ull;   // read before the first window
    return true;
}

uint64_t ExpertTiers::on_drive_alone() const {
    const bool ram = src_.ram().complement_ready();
    const int64_t lent = first_lent(tier_);
    uint64_t bytes = 0;
    for (int layer = 0; layer < tier_.live; ++layer)
        for (int e = 0; e < tier_.experts; ++e) {
            const int32_t slot = tier_.slot_of[index_of(tier_, {layer, e})];
            if ((slot < 0 || slot >= lent) && !(ram && src_.ram().has_resident(layer, e))) bytes += m_.layer_bytes[(size_t) layer];
        }
    return bytes;
}

ExpertMemory ExpertTiers::memory() const {
    const int64_t most = std::max<int64_t>((int64_t) tier_.at.size() - 1, 0);
    return {tier_.slots, most, slots_.mapped_bytes(), most > 0 ? round_up(tier_.at.back() + m_.read_past, granule_) : 0, ram_bytes()};
}

void ExpertTiers::unlock_ram() {
    std::string err;
    if (src_.ram().complement_ready() && !src_.ram().unpin_complement(err)) basalt::log::info(m_.tag, "the RAM copy stays page-locked (%s)", err.c_str());
}

void ExpertTiers::lock_ram() {
    constexpr int kLockers = 4;
    if (!src_.ram().complement_unpinned()) return;
    std::string err;
    src_.ram().repin_start(kLockers);
    if (!src_.ram().repin_finish(err)) throw Failure("the RAM copy cannot be page-locked again: " + err);
    places_ = ~0ull;   // read before the next window
}

void ExpertTiers::rerank_ram() {
    if (!src_.ram().complement_ready() || !src_.app_cache_on()) return;
    stand_still();
    const Clock::time_point t0 = Clock::now();
    const std::vector<core::detail::RerankMove> moves = core::detail::choose_rerank_moves(
        recent_, m_.layers, m_.experts, [&](int64_t l, int64_t e) { return src_.ram().has_resident(l, e); },
        [&](int64_t l, int64_t e) { return src_.in_ram(l, e); });
    uint64_t moved = 0;
    int n = 0;
    for (const core::detail::RerankMove& m : moves) {
        if (moved >= kRerankBytes) break;
        const uint64_t bytes = src_.rerank_swap(m.layer, m.in, m.out);
        moved += bytes, n += bytes > 0;
    }
    if (!follows())
        for (float& r : recent_) r *= 0.5f;
    if (n > 0) basalt::log::info(m_.tag, "RAM tier: %d experts moved in from the application cache (%.2f GiB, %.0f ms)", n, gib(moved), ms_since(t0));
}

void ExpertTiers::save_profile(const std::string& path, const char* why) const {
    const Ranked ranked = core::rank_learned_profile(tier_.layers, tier_.experts, holds(tier_), heat_, ranking_);
    std::string err;
    if (core::write_expert_profile(path, tier_.layers, tier_.experts, ranked, err))
        basalt::log::info(m_.tag, "expert profile saved to %s (%s)", path.c_str(), why);
    else
        basalt::log::warn(m_.tag, "the expert profile was not saved: %s", err.c_str());
}

}  // namespace basalt::next
