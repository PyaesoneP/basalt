// src/next/act/parking.cpp - see parking.hpp.
#include "next/act/parking.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/protocol.hpp"
#include "next/calc/parking.hpp"
#include "next/data/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <utility>

namespace basalt::next {
namespace {

using Clock = std::chrono::steady_clock;
using core::ConversationCheckpoint;
using core::ConversationKv;
using core::SavedConversation;

constexpr const char* kTag = "basalt serve";
constexpr uint64_t kWaitingForDisk = 4 * kGiB;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::vector<core::ConversationImageKey> keys_of(const std::vector<Image>& images) {
    std::vector<core::ConversationImageKey> keys;
    for (const Image& i : images) keys.push_back({i.start, i.key});
    return keys;
}
Text text_of(const ConversationCheckpoint& c, bool steered) {
    Text t{c.ids, {}, steered};
    for (const core::ConversationImageKey& i : c.imgs) t.images.push_back({i.start, i.hash});
    return t;
}
int64_t deepest_of(const SavedConversation& c) {
    int64_t most = 0;
    for (const ConversationCheckpoint& k : c.checkpoints) most = std::max(most, (int64_t) k.ids.size());
    return most;
}

/// The conversation without its bytes: what it holds, and what each of its checkpoints does.
SavedConversation named(const Text& live, const Checkpoints& checkpoints) {
    SavedConversation out;
    out.live.ids = live.ids, out.live.imgs = keys_of(live.images), out.cvec = live.steered;
    for (const Text* const held : checkpoints.held()) {
        ConversationCheckpoint c;
        c.source = out.checkpoints.empty() ? ConversationCheckpoint::kRoot : ConversationCheckpoint::kTurnEnd;
        c.ids = held->ids, c.imgs = keys_of(held->images);
        out.checkpoints.push_back(std::move(c));
    }
    return out;
}

template <class Kv>
auto buffers_of(Kv& kv) { return std::array{&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled}; }

/// The copies between a cache's rows and its buffers, past the first `from` bytes of each.
template <class Kv>
void copies(const CacheRows& rows, Kv& kv, const std::array<uint64_t, 5>& from, std::vector<RowCopy>& list) {
    const auto at = rows.arrays();
    const auto ram = buffers_of(kv);
    for (size_t i = 0; i < at.size(); ++i)
        (void) ram[i]->visit(from[i], ram[i]->size() - from[i], [&](auto* p, size_t n, size_t offset) {
            list.push_back({at[i].at + offset, const_cast<uint8_t*>(p), n});
            return true;
        });
}

/// What the buffers hold.
void name(ConversationKv& kv, const CacheRows& r) {
    kv.format = r.format, kv.cells = r.rows, kv.heads = r.heads, kv.head_dim = r.head_dim, kv.page_size = r.page;
    kv.pooled_rows = r.index_rows, kv.idx_dim = r.index_dim;
}

bool fits(const ConversationKv& kv, const CacheRows& r) {
    const auto at = r.arrays();
    const auto ram = buffers_of(kv);
    for (size_t i = 0; i < at.size(); ++i)
        if (ram[i]->size() != at[i].bytes) return false;
    return kv.format == r.format && kv.cells == r.rows && kv.heads == r.heads && kv.head_dim == r.head_dim && kv.page_size == r.page;
}

/// What the bytes of a parked conversation depend on.
uint64_t identity_of(const Engine& engine, const std::string& pack) {
    const std::string text = "basalt next conversation " + engine.facts().parked_as + " state " + std::to_string(engine.facts().state_bytes);
    return core::conversation_store_hash_file(pack, core::conversation_store_hash(text.data(), text.size(), 1));
}

}  // namespace

Parking::Parking(Engine& engine, const ParkingRules& rules, const std::string& pack)
    : engine_(engine), rules_(rules), ram_(rules.ram, (size_t) std::max<int64_t>(rules.most, 0)) {
    if (rules_.ram == 0 && rules_.disk == 0) return;
    if (engine_.facts().parked_as.empty()) {
        basalt::log::warn(kTag, "conversation cache off: this model's conversations are not parked");
        rules_ = {}, ram_ = core::ConversationCache(0, 0);
        return;
    }
    if (rules_.disk == 0) return;
    const Clock::time_point t0 = Clock::now();
    std::string err;
    disk_.set_row_cells(engine_.facts().index_step);
    if (!disk_.open(rules_.folder, identity_of(engine_, pack), rules_.disk, err)) {
        rules_.disk = 0;
        basalt::log::warn(kTag, "conversation cache on disk off: %s", err.c_str());
        return;
    }
    ram_.set_spill(true);
    const core::ConversationStore::Stats s = disk_.stats();
    basalt::log::info(kTag, "conversation cache on disk: %s, %zu conversations of this model (%.2f GiB), budget %llu MiB, indexed in %.0f ms",
                      rules_.folder.c_str(), s.files, (double) s.bytes / (double) kGiB, (unsigned long long) (rules_.disk / kMiB), ms_since(t0));
}

// ---- off a shelf

Parking::Found Parking::find(const Text& prompt) const {
    if (rules_.ram == 0 && rules_.disk == 0) return {};
    const std::vector<core::ConversationImageKey> images = keys_of(prompt.images);
    const int64_t ram = ram_.best(prompt.ids, images, prompt.steered).tokens;
    const int64_t disk = disk_.enabled() ? disk_.best(prompt.ids.data(), prompt.ids.size(), images, prompt.steered).tokens : 0;
    return {std::max(ram, disk), disk > ram};
}

std::unique_ptr<SavedConversation> Parking::take(const Text& prompt, const Found& found) {
    const std::vector<core::ConversationImageKey> images = keys_of(prompt.images);
    if (!found.on_disk) {
        const core::ConversationCache::Match m = ram_.best(prompt.ids, images, prompt.steered);
        return m.tokens > 0 ? std::make_unique<SavedConversation>(ram_.take(m.index)) : nullptr;
    }
    const core::ConversationStore::Match m = disk_.best(prompt.ids.data(), prompt.ids.size(), images, prompt.steered);
    const Clock::time_point t0 = Clock::now();
    if (m.tokens == 0 || !admitted(disk_.load_bytes(m), m.tokens)) return nullptr;
    auto out = std::make_unique<SavedConversation>();
    std::string err;
    if (!disk_.load(m, *out, err)) {
        basalt::log::warn(kTag, "conversation cache: reading from disk failed (%s); the file is dropped", err.c_str());
        return nullptr;
    }
    basalt::log::info(kTag, "conversation cache: read %lld tokens from disk in %.1f ms (%.2f GB of state)", (long long) m.tokens, ms_since(t0),
                      (double) out->bytes() / 1e9);
    return out;
}

int64_t Parking::put_back(SavedConversation& in, Text& live, Checkpoints& checkpoints) {
    const Clock::time_point t0 = Clock::now();
    const int64_t pos = restore(in, true);
    if (pos == 0) return 0;
    live = text_of(in.live, in.cvec);
    bring_checkpoints(in, checkpoints);
    const double ms = ms_since(t0);
    basalt::log::info(kTag, "conversation cache: restored %lld tokens in %.1f ms", (long long) pos, ms);
    tell(pos, ms);
    return pos;
}

int64_t Parking::restore(const SavedConversation& in, bool shrink) {
    const auto pos = (int64_t) in.live.ids.size();
    engine_.fit(pos, shrink);
    const std::vector<CacheRows> rows = engine_.cache_rows(pos);
    bool whole = pos > 0 && in.kv.size() == rows.size() && in.live.state_a.size() == engine_.facts().state_bytes;
    for (size_t i = 0; whole && i < rows.size(); ++i) whole = fits(in.kv[i], rows[i]);
    if (!whole) {
        basalt::log::warn(kTag, "conversation cache: discard a conversation of another form");
        return 0;
    }
    std::vector<RowCopy> list;
    for (size_t i = 0; i < rows.size(); ++i) copies(rows[i], in.kv[i], {}, list);
    engine_.copy_rows(list, false);
    engine_.load_state(pos, in.live.state_a.data());
    return pos;
}

void Parking::bring_checkpoints(const SavedConversation& in, Checkpoints& checkpoints) const {
    const size_t state = engine_.facts().state_bytes;
    checkpoints.clear();
    for (const ConversationCheckpoint& c : in.checkpoints) {
        if (c.state_a.size() != state) continue;
        uint8_t* const block = checkpoints.take();
        std::memcpy(block, c.state_a.data(), state);
        checkpoints.keep(text_of(c, in.cvec), block);
    }
}

// ---- onto one

Leaving Parking::leaving(const SavedConversation& c, int64_t kept) const {
    const std::vector<int32_t>& ids = c.live.ids;
    return {(int64_t) ids.size(), deepest_of(c), kept, disk_.enabled() ? disk_.best(ids.data(), ids.size(), c.live.imgs, c.cvec).tokens : 0};
}

/// Whether the RAM has room for a copy of `bytes`.
bool Parking::admitted(uint64_t bytes, int64_t tokens) {
    uint64_t floor = 0;
    const bool guard = platform::ram_guard_level(nullptr, &floor) == platform::RamLevel::Ok;
    const core::Admission a = core::conversation_admission(guard, floor, core::conversation_available_memory(), bytes, rules_.left_free);
    if (a) {
        if (const uint64_t n = refusals_.admitted(); n > 0)
            basalt::log::info(kTag, "conversation cache: RAM admission open again: %llu refused while it was closed, %llu since startup",
                              (unsigned long long) n, (unsigned long long) refusals_.total());
        return true;
    }
    if (refusals_.refused())
        basalt::log::warn(kTag, "conversation cache: parking refused for %lld tokens (snapshot %llu MiB): %s; closed until free RAM recovers",
                          (long long) tokens, (unsigned long long) (bytes / kMiB), core::conversation_refusal(a).c_str());
    tell();
    return false;
}

void Parking::copy_whole(const Checkpoints& checkpoints, const std::vector<CacheRows>& rows, SavedConversation& to) {
    const size_t state = engine_.facts().state_bytes;
    for (size_t i = 0; i < to.checkpoints.size(); ++i) to.checkpoints[i].state_a.assign(checkpoints.state(i), checkpoints.state(i) + state);
    copy_out(rows, to);
}

/// The rows that `to` has not for good, and the state.
void Parking::copy_out(const std::vector<CacheRows>& rows, SavedConversation& to) {
    std::vector<RowCopy> list;
    to.kv.resize(rows.size()), to.layer_hi = (int64_t) rows.size();
    to.live.state_a.resize(engine_.facts().state_bytes);
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto at = rows[i].arrays();
        const auto ram = buffers_of(to.kv[i]);
        for (size_t a = 0; a < at.size(); ++a) ram[a]->resize_for_overwrite(at[a].bytes);
        copies(rows[i], to.kv[i], bytes_for_good(rows[i], to.kv[i].cells, to.kv[i].pooled_rows), list);
    }
    engine_.save_state((int64_t) to.live.ids.size(), to.live.state_a.data());
    engine_.copy_rows(list, true);
    for (size_t i = 0; i < rows.size(); ++i) name(to.kv[i], rows[i]);
}

bool Parking::lift(const Text& live, const Checkpoints& checkpoints, std::unique_ptr<SavedConversation>& copy) {
    const auto tokens = (int64_t) live.ids.size();
    const std::vector<CacheRows> rows = engine_.cache_rows(tokens);
    const uint64_t takes = parked_bytes(rows, tokens, engine_.facts().state_bytes, (int64_t) (copy ? copy->checkpoints.size() : checkpoints.size()) + 1);
    const uint64_t has = copy ? copy->bytes() : 0;
    if (!admitted(takes - std::min(takes, has), tokens)) return false;
    try {
        if (copy) {
            copy->live.ids = live.ids;
            copy_out(rows, *copy);
        } else {
            auto whole = std::make_unique<SavedConversation>(named(live, checkpoints));
            copy_whole(checkpoints, rows, *whole);
            copy = std::move(whole);
        }
    } catch (const std::bad_alloc&) {
        return false;
    }
    return true;
}

void Parking::park(const Text& live, const Checkpoints& checkpoints, int64_t kept, uint64_t beside) {
    if (rules_.ram == 0 && rules_.disk == 0) return;
    SavedConversation out = named(live, checkpoints);
    const Leaving c = leaving(out, kept);
    Shelf shelf = shelf_for(c, rules_);
    if (shelf == Shelf::None) return;
    ram_.drop_superseded(out.live.ids, out.live.imgs, out.checkpoints, out.cvec);
    const std::vector<CacheRows> rows = engine_.cache_rows(c.tokens);
    const uint64_t bytes = parked_bytes(rows, c.tokens, engine_.facts().state_bytes, (int64_t) checkpoints.size() + 1);
    if (shelf == Shelf::Ram && !ram_.make_room(bytes, beside)) shelf = worth_disk(c, rules_) ? Shelf::Disk : Shelf::None;   // larger than it
    spill();
    if (shelf == Shelf::Disk && (disk_.queued_bytes() + bytes > kWaitingForDisk || !disk_.fits(bytes))) shelf = Shelf::None;
    if (shelf == Shelf::None)
        return basalt::log::info(kTag, "conversation cache: skip parking (%llu MiB have no room)", (unsigned long long) (bytes / kMiB));
    if (!admitted(bytes, c.tokens)) return;
    const Clock::time_point t0 = Clock::now();
    try {
        copy_whole(checkpoints, rows, out);
        const uint64_t took = out.bytes();
        const bool kept_it = shelf == Shelf::Ram ? ram_.put(std::move(out), beside) : disk_.put(std::move(out), kWaitingForDisk);
        spill();
        basalt::log::info(kTag, "conversation cache: %s %lld tokens in %.1f ms; parked=%zu bytes=%zu evictions=%zu snapshot_bytes=%llu%s",
                          kept_it ? "parked" : "skipped", (long long) c.tokens, ms_since(t0), ram_.size(), ram_.bytes(), ram_.evictions(),
                          (unsigned long long) took, shelf == Shelf::Disk ? " (to disk)" : "");
        tell();
    } catch (const std::bad_alloc&) {   // the live conversation is as it was
        basalt::log::warn(kTag, "conversation cache: allocation failed; skip parking");
    }
}

bool Parking::to_disk(SavedConversation&& c) {
    return worth_disk(leaving(c, 0), rules_) && disk_.put(std::move(c), kWaitingForDisk);
}

/// What had to leave the RAM.
void Parking::spill() {
    for (SavedConversation& c : ram_.take_spilled()) (void) to_disk(std::move(c));
}

void Parking::write_out(const Text* live, const Checkpoints& checkpoints) {
    if (!disk_.enabled() || live == nullptr) return;
    SavedConversation out = named(*live, checkpoints);
    const Leaving c = leaving(out, 0);
    if (!worth_disk(c, rules_)) return;
    const std::vector<CacheRows> rows = engine_.cache_rows(c.tokens);
    const uint64_t bytes = parked_bytes(rows, c.tokens, engine_.facts().state_bytes, (int64_t) checkpoints.size() + 1);
    if (!disk_.fits(bytes) || !admitted(bytes, c.tokens)) return;
    const Clock::time_point t0 = Clock::now();
    try {
        copy_whole(checkpoints, rows, out);
        if (disk_.put(std::move(out), kWaitingForDisk))
            basalt::log::info(kTag, "conversation cache: %lld tokens to disk between requests (captured in %.0f ms)", (long long) c.tokens, ms_since(t0));
    } catch (const std::bad_alloc&) {
        basalt::log::warn(kTag, "conversation cache: allocation failed; not written to disk");
    }
}

void Parking::close(const Text* live, const Checkpoints& checkpoints) {
    if (!disk_.enabled()) return;
    while (ram_.size() > 0) {
        (void) to_disk(ram_.take(ram_.size() - 1));
        disk_.flush();   // one at a time in RAM
    }
    write_out(live, checkpoints);
    disk_.flush();
}

void Parking::shed() {
    const size_t parked = ram_.size(), freed = ram_.clear();
    spill();
    if (freed > 0) basalt::log::info(kTag, "RAM guard: %zu parked conversations (%zu MiB) leave RAM", parked, freed / (size_t) kMiB);
}

void Parking::tell(int64_t restored, double ms) const {
    protocol::emit_text(protocol::conversation_line(ram_.size(), ram_.bytes(), ram_.evictions(), refusals_.total(), restored, ms));
}

}  // namespace basalt::next
