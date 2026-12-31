// src/next/act/cache_room.hpp - the memory behind a conversation's caches, which follows its length. What the caches take on
// the card comes out of the last slots of the expert tier, and goes back to them.
//
// Threads: the one that drives the card, between windows.
#pragma once

#include "basalt/core/kv_arena.hpp"
#include "next/act/expert_tiers.hpp"
#include "next/calc/conversation.hpp"

#include <functional>

namespace basalt::next {

class CacheRoom {
public:
    /// Nothing has memory before the first fit().
    CacheRoom(const char* tag, int64_t context, const CacheSteps& steps) : tag_(tag), context_(context), steps_(steps) {}

    /// Address ranges for `context` positions in pages of `page` positions, page_bytes[i] a page of array i and past[i] bytes
    /// behind its last page. Its rows are on the card for the first on_card[i] positions, to a driver's page, and for the others
    /// in page-locked RAM, which the card reads and writes in place.
    void open(const std::vector<uint64_t>& page_bytes, const std::vector<int64_t>& on_card, int64_t page = 1, const std::vector<uint64_t>& past = {});
    core::KvArena& arrays() { return arrays_; }

    /// Room for a conversation at `pos`; what it has past that is given back when `shrink`. A failure marked refused left
    /// everything as it was.
    void fit(int64_t pos, bool shrink);

    /// The bytes of the card a tier may take, and those of them the caches may ask back.
    struct Share {
        uint64_t room = 0, elastic = 0;
    };
    /// From now on `tiers` shares with the caches what the card has left but for `reserve`.
    Share share_with(ExpertTiers& tiers, uint64_t reserve);

    /// `work` with `bytes` of the card free for what it allocates: what lacks comes out of the tier's last slots for the time.
    void with_free(uint64_t bytes, const std::function<void()>& work);

    /// The tier leaves `bytes` of the card free from now on, down to `least` bytes of its own, up to its share.
    void leave_free(uint64_t bytes, uint64_t least);
    /// The tier gives up its slots, and its RAM copy the driver's lock; wake() ends that, with `reserve` left free.
    void sleep();
    void wake(uint64_t reserve, uint64_t least);

private:
    void back(int64_t cells, bool grow);
    uint64_t tier_room(int64_t cells) const;

    const char* tag_;
    int64_t context_;
    CacheSteps steps_;
    core::KvArena arrays_;
    int64_t cells_ = 0;
    ExpertTiers* tiers_ = nullptr;
    uint64_t room_ = 0, taken_ = 0;   // the shared bytes, and those the caches had before
    uint64_t share_ = 0;              // the shared bytes at the start
};

}  // namespace basalt::next
