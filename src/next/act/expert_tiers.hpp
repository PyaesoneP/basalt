// src/next/act/expert_tiers.hpp - the experts' copies in VRAM and in page-locked RAM, and the tables that say where they are.
//
// The tables on the card and their host copies are the same between windows, and change only there.
//
// Threads: one that copies experts into slots beside the windows, those a window admitted or a swap brings; settle() joins it. Everything else runs on the
// thread that drives the card.
#pragma once

#include "basalt/core/file_expert_source.hpp"
#include "basalt/core/kv_arena.hpp"
#include "next/act/blob_copier.hpp"
#include "next/act/device.hpp"
#include "next/calc/swaps.hpp"
#include "next/calc/vram_tier.hpp"
#include "next/data/engine.hpp"

#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::next {

struct TierModel {
    const char* tag = "";                  ///< the log lines'
    int layers = 0, experts = 0, live = 0;
    std::vector<uint64_t> layer_bytes;     ///< [layer] a blob's
    uint64_t read_past = 0;                ///< bytes the experts' products load past the last blob
    int fills = 0, filled = 0;             ///< the copies' stream, and the event at their end
};
/// The tables on the card, each [layer][expert].
struct TierTables {
    unsigned long long *card = nullptr, *ram = nullptr;   ///< the address in VRAM and in RAM, or 0 (ram null: none is kept)
    int32_t* slot = nullptr;                              ///< the slot, or -1 (null: not kept)
};

class ExpertTiers {
public:
    ExpertTiers(Device& card, core::FileExpertSource& src, BlobCopier& copier, TierModel model, const TierTables& tables, Ranked ranking);
    ~ExpertTiers();

    /// The bytes slots can take of `room`.
    uint64_t usable(uint64_t room) const;
    /// The VRAM tier with the slots of `at`, its first experts copied in; the caches never ask for the first `always` bytes of
    /// its room.
    void open(std::vector<uint64_t> at, uint64_t always);
    /// The slots within `room` bytes have memory from now on, the others none.
    void resize(uint64_t room);
    int64_t slots() const { return tier_.slots; }
    const uint8_t* base() const { return slots_.array(0); }
    const VramTier& tier() const { return tier_; }

    /// The most used experts without a slot in page-locked RAM, `headroom` bytes of which stay free; whether the card reads
    /// them there.
    bool open_ram(uint64_t budget, uint64_t headroom);
    /// The most a budget can be now with `headroom` bytes left free.
    uint64_t ram_room(uint64_t headroom) const;
    ExpertMemory memory() const;
    /// The bytes of the experts that are neither in the RAM copy nor in a slot which stays when slots are lent.
    uint64_t on_drive_alone() const;
    /// Around a suspension of the process: the RAM copy is no longer page-locked for the card, and is again.
    void unlock_ram();
    void lock_ram();
    uint64_t ram_bytes() const { return src_.ram().complement_ready() ? src_.ram().resident_bytes() : 0; }
    /// Before a request: the experts lately routed most (counted) that the source has in RAM anyway take the places of the
    /// least used ones in the RAM copy.
    void rerank_ram();

    /// The tier follows what windows route from now on; before open_ram, which keeps free places for the experts that go.
    void follow(const Following& how) { following_ = how; }
    bool follows() const { return following_.every > 0; }
    /// Before a window: finished copies are in the tables, a round of swaps goes a step on, and so do the RAM copy's places.
    void settle();
    /// The experts a window routed ([layer * experts + expert]) into free slots, `most` of them, while the next runs.
    void admit(const std::vector<int32_t>& routed, int most);
    /// Counts them for rerank_ram and save_profile.
    void count(const std::vector<int32_t>& routed);
    /// What a prompt's `rows` routed ([layer * experts + expert]), for the swaps that follow.
    void count_prompt(const std::vector<uint32_t>& routed, int64_t rows) { recent_ = counts_after_prompt(std::move(recent_), routed, rows, tier_); }
    int64_t swapped() const { return swapped_; }

    /// The last `n` slots' addresses, for work between windows; their experts are off the card until take_back().
    std::vector<unsigned long long> lend(int n);
    /// The same of as many as make `bytes` in one piece from a multiple of kAlign on: its address.
    uint64_t lend_bytes(uint64_t bytes);
    /// The bytes all of the slots make.
    uint64_t slot_bytes() const { return tier_.slots > 0 ? tier_.at[(size_t) tier_.slots] : 0; }
    void take_back();
    /// `work` in `bytes` of the last slots, which are the experts' again on every way out. No window runs meanwhile.
    void lend_to(uint64_t bytes, const std::function<void(uint8_t* at)>& work);

    /// [layer][expert] as on the card; ram_at is empty where nothing is staged.
    const std::vector<unsigned long long>& card_at() const { return card_at_; }
    const std::vector<unsigned long long>& ram_at() const { return ram_at_; }
    bool off_card() const { return off_card_; }
    const Ranked& ranking() const { return ranking_; }
    /// The ranking with what was routed since, into a profile.
    void save_profile(const std::string& path, const char* why) const;

private:
    void publish();
    void publish_ram();
    void land();
    void stand_still();
    void swap_on();
    void change(TierChange c);
    void start_reading(const std::vector<InSlot>& list);
    void copy_in(const std::vector<InSlot>& list);
    void fill_beside(std::vector<InSlot> experts);
    void check_first_slot(const InSlot& p);

    Device& card_;
    core::FileExpertSource& src_;
    BlobCopier& copier_;
    TierModel m_;
    TierTables t_;
    Ranked ranking_;
    VramTier tier_;
    core::KvArena slots_;   // in pages of granule_ bytes
    uint64_t granule_ = 0;
    std::thread filler_;
    std::string fill_failed_;
    std::vector<unsigned long long> card_at_, ram_at_;
    uint64_t places_ = 0;
    bool off_card_ = true;
    std::vector<double> heat_;    // since the start
    std::vector<float> recent_;   // halved at every rerank_ram, or fading with the rounds of swaps

    Following following_;
    struct Leaves {
        Swap swap;
        bool to_ram = false;
        uint64_t place = 0;   // in the RAM copy
    };
    std::vector<Leaves> leaving_;   // a round's first step: still read from their slots
    std::vector<Swap> coming_;      // its second: into these
    std::vector<int32_t> places_in_ranking_;
    int64_t windows_ = 0, swapped_ = 0;
    bool more_swaps_ = false;
};

}  // namespace basalt::next
