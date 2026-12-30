// src/next/act/cache_room.cpp - see cache_room.hpp.
#include "next/act/cache_room.hpp"

#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "next/calc/vram_tier.hpp"
#include "next/data/memory.hpp"

#include <algorithm>
#include <chrono>
#include <exception>

namespace basalt::next {

void CacheRoom::open_on_card(const std::vector<uint64_t>& page_bytes, int64_t page, const std::vector<uint64_t>& past) {
    std::string err;
    if (!card_.open(page_bytes, (context_ + page - 1) / page, page, err, past)) throw Failure(err);
    card_.set_extent_cells(steps_.step);
}

void CacheRoom::open_in_ram(const std::vector<uint64_t>& page_bytes, int64_t from) {
    std::string err;
    if (!ram_.open(page_bytes, context_ - from, 1, err, {}, core::vmm::Backing::Host)) throw Failure(err);
    ram_.set_extent_cells(steps_.step);
    ram_from_ = from;
}

CacheRoom::Share CacheRoom::share_with(ExpertTiers& tiers, uint64_t reserve) {
    const uint64_t free = Device::free_bytes();
    tiers_ = &tiers;
    room_ = share_ = free - std::min(free, reserve);
    taken_ = card_.mapped_bytes();
    return {room_, std::min(room_, card_.grow_bytes(context_))};
}

/// What the tier may take beside caches for `cells` positions.
uint64_t CacheRoom::tier_room(int64_t cells) const {
    const uint64_t want = card_.bytes_for(cells), more = want - std::min(taken_, want);
    return room_ - std::min(room_, more);
}

void CacheRoom::back(int64_t cells, bool grow) {
    std::string err;
    const auto follow = [&](core::KvArena& a, int64_t n) {
        if (a.valid() && !(grow ? a.map(n, err) : a.unmap(n, err))) throw Failure(err);
    };
    const auto slots = [&] {
        if (tiers_ != nullptr) tiers_->resize(tier_room(cells));
    };
    // on the card the one that shrinks goes first
    if (grow) follow(ram_, std::max<int64_t>(0, cells - ram_from_)), slots(), follow(card_, cells);
    else follow(card_, cells), slots(), follow(ram_, std::max<int64_t>(0, cells - ram_from_));
}

void CacheRoom::fit(int64_t pos, bool shrink) {
    const int64_t want = cells_for(pos, context_, steps_), had = cells_;
    if (want == had || (want < had && !shrink)) return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::string what = "room for " + std::to_string(want) + " positions: ";
    try {
        back(want, want > had);
    } catch (const std::exception& e) {
        if (want < had || had == 0) throw Failure(what + e.what());
        try {
            back(had, false);
        } catch (const std::exception& again) {
            throw Failure(what + e.what() + "; then " + again.what());
        }
        throw Failure(what + e.what(), true);
    }
    cells_ = want;
    if (had > 0)
        basalt::log::info(tag_, "caches backed for %lld positions (%lld before) in %.0f ms: %.0f MiB on the card, %.2f GiB in RAM, %lld "
                          "expert slots", (long long) want, (long long) had,
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                          (double) card_.mapped_bytes() / (double) kMiB, (double) ram_.mapped_bytes() / (double) kGiB,
                          (long long) (tiers_ != nullptr ? tiers_->slots() : 0));
}

void CacheRoom::leave_free(uint64_t bytes, uint64_t least) {
    if (tiers_ == nullptr) throw Failure("this start keeps no experts on the card", true);
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t had = tiers_->slots();
    room_ = room_leaving(bytes, Device::free_bytes(), tiers_->memory().card, room_ - tier_room(cells_), least, share_);
    tiers_->resize(tier_room(cells_));
    basalt::log::info(tag_, "%lld expert slots, %lld before, in %.0f ms: %llu MiB of the card are free", (long long) tiers_->slots(), (long long) had,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                      (unsigned long long) (Device::free_bytes() / kMiB));
}

void CacheRoom::sleep() {
    leave_free(~0ull, 0);
    tiers_->unlock_ram();
}

void CacheRoom::wake(uint64_t reserve, uint64_t least) {
    tiers_->lock_ram();
    leave_free(reserve, least);
}

void CacheRoom::with_free(uint64_t bytes, const std::function<void()>& work) {
    const uint64_t free = Device::free_bytes();
    if (tiers_ == nullptr || free >= bytes) return work();
    const uint64_t room = tier_room(cells_);
    tiers_->resize(room - std::min(room, bytes - free));
    std::exception_ptr failed;
    try {
        work();
    } catch (...) {
        failed = std::current_exception();
    }
    tiers_->resize(room);
    if (failed) std::rethrow_exception(failed);
}

}  // namespace basalt::next
