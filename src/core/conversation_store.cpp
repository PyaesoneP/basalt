// src/core/conversation_store.cpp - see include/basalt/core/conversation_store.hpp.
//
// The files share one container format (conversation_container.hpp).
// A conversation file `<identity>-<key>.bcs` holds the live tokens, pictures and state, the checkpoint lengths with
// their state files' keys, the K/V layers' shapes, the K/V past its last whole block and the keys of the blocks below.
// A block file `<identity>-b<key>.bcs` holds kBlockCells cells of every K/V layer, a state file `<identity>-s<key>.bcs`
// one checkpoint's state.  Both are keyed by the token prefix they belong to and by their bytes, so a conversation
// written again a few turns on, or another one that starts the same way with the same bytes, refers to the files that
// are there and writes only the new ones.  Block and state files nobody refers to are removed between writes.
// A conversation stores the state of its root checkpoint (the end of the system prompt) and of its last kTurnStates
// turn ends; the checkpoints a stride inside a long prompt and older turn ends are not written.
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/conversation_container.hpp"
#include "basalt/core/conversation_load.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <functional>
#include <limits>

namespace basalt::core {

using namespace conversation_file;

namespace {

constexpr uint64_t kSpaceFloor = 4ull << 30;   // a write leaves this much of the volume free
constexpr int64_t kBlockCells = 4096;      // K/V cells per block file
constexpr int64_t kOrphanAge = 60;         // seconds: a younger unreferenced file may be another process's write
constexpr int kTurnStates = 3;             // turn-end states a stored conversation keeps beside its root
constexpr int64_t kLiveSlack = 4096;       // a live end at most this far past the last checkpoint is stored as of it


size_t count_imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens) {
    size_t n = 0;
    for (const auto& k : all)
        if (k.start < tokens) ++n;
    return n;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ index entries

struct ConversationStore::Job {
    SavedConversation image;
    std::string name;
    uint64_t key = 0, bytes = 0;
    std::vector<std::string> held;            ///< part files it refers to, counted while it is written
    std::vector<uint64_t> blocks, check_keys;
};

struct ConversationStore::Entry {
    uint64_t id = 0;                          ///< monotonic entry identity (stable across vector erasures)
    std::string name;                         ///< file name in the directory
    uint64_t key = 0, bytes = 0, used = 0;
    bool mine = true;                         ///< written under this identity (others count for the budget only)
    bool cvec = true;
    std::vector<int32_t> ids;                 ///< live tokens
    std::vector<ConversationImageKey> imgs;   ///< live pictures
    std::vector<int64_t> checks;              ///< checkpoint lengths, in stored order
    std::vector<uint64_t> check_keys;         ///< each checkpoint's state file
    std::vector<uint8_t> sources;             ///< what took each checkpoint (ConversationCheckpoint::Source)
    std::vector<uint64_t> blocks;             ///< the K/V block files, in cell order
    std::vector<std::string> refs;            ///< the part files counted for it
    std::vector<Section> table;               ///< the file's sections (empty while queued)
    Header head{};
    std::shared_ptr<Job> job;                 ///< queued, not yet written
};

// ------------------------------------------------------------------------------------------------ file reading

namespace {


}  // namespace

// ------------------------------------------------------------------------------------------------ open and index

ConversationStore::ConversationStore() = default;

ConversationStore::~ConversationStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

bool ConversationStore::open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error) {
    if (open_) { error = "conversation store: already open"; return false; }
    if (dir.empty() || !basalt::platform::make_dirs(dir)) {
        error = "conversation store: cannot create the directory " + dir;
        return false;
    }
    dir_ = dir;
    identity_ = identity;
    budget_ = budget;
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir_, files)) {
        error = "conversation store: cannot list " + dir;
        return false;
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.mtime < b.mtime; });
    const int64_t now = basalt::platform::file_time_now();
    const std::string prefix = hex16(identity_) + "-";
    for (const auto& f : files) {
        const std::string path = dir_ + "/" + f.name;
        if (f.name.size() > 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) {
            // a write cut short an hour ago or more (a newer one may be another process's write in progress)
            if (now - f.mtime >= 3600) basalt::platform::remove_file(path);
            continue;
        }
        if (f.name.size() <= 4 || f.name.compare(f.name.size() - 4, 4, kExt) != 0) continue;
        const NameKind nk = name_kind(f.name, prefix);
        if (nk == NameKind::kBlock || nk == NameKind::kState) {   // checked when a conversation reads it
            PartFile& p = parts_[f.name];
            p.bytes = f.bytes;
            p.mtime = f.mtime;
            continue;
        }
        auto e = std::make_unique<Entry>();
        e->id = ++next_id_;
        e->name = f.name;
        e->bytes = f.bytes;
        e->used = ++clock_;
        e->mine = nk == NameKind::kConversation;
        if (e->mine) {
            std::string why;
            ReadFd rf(path);
            std::vector<uint64_t> hashes;
            bool ok = rf.fd >= 0 && read_index(rf.fd, f.bytes, e->head, e->table, hashes, why) &&
                      e->head.identity == identity_ && e->head.file_kind == kConversationFile;
            if (ok) {
                const Section* ids = nullptr;
                const Section* imgs = nullptr;
                const Section* refs = nullptr;
                for (const Section& s : e->table) {
                    if (s.kind == kIds) ids = &s;
                    if (s.kind == kImgs) imgs = &s;
                    if (s.kind == kRefs) refs = &s;
                    if (s.kind == kCheck) {
                        e->checks.push_back(s.meta[0]);
                        e->check_keys.push_back((uint64_t) s.meta[2]);
                        e->sources.push_back(s.meta[3] == ConversationCheckpoint::kPeriodic ||
                                                     s.meta[3] == ConversationCheckpoint::kRoot
                                                 ? (uint8_t) s.meta[3] : (uint8_t) ConversationCheckpoint::kTurnEnd);
                    }
                }
                ok = ids && imgs && refs && ids->bytes == (uint64_t) e->head.n_ids * 4 &&
                     imgs->bytes == (uint64_t) e->head.n_imgs * sizeof(ConversationImageKey) &&
                     refs->bytes == (uint64_t) e->head.n_blocks * 8 &&
                     (int64_t) e->checks.size() == e->head.n_checks;
                if (ok) {
                    e->ids.resize((size_t) e->head.n_ids);
                    e->imgs.resize((size_t) e->head.n_imgs);
                    e->blocks.resize((size_t) e->head.n_blocks);
                    std::vector<Part> parts(3);
                    parts[0] = {0, ids, ids->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->ids.data()) + at, p, n); }};
                    parts[1] = {0, imgs, imgs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->imgs.data()) + at, p, n); }};
                    parts[2] = {0, refs, refs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->blocks.data()) + at, p, n); }};
                    uint64_t read = 0;
                    size_t bad = 0;
                    ok = read_parts({Source{rf.fd, &hashes}}, parts, read, why, bad, read_bufs_);
                }
                ok = ok && key_of(e->ids, e->imgs, e->head.cvec != 0) == e->head.key;
                for (int64_t c : e->checks) ok = ok && c > 0 && c <= e->head.n_ids;
            }
            if (!ok) {   // fail closed: a file of this identity that does not check out is removed
                basalt::log::warn("basalt serve", "conversation cache: %s dropped (%s)", f.name.c_str(),
                                  why.empty() ? "its tokens do not match its key" : why.c_str());
                rf.close();
                basalt::platform::remove_file(path);
                ++stats_.dropped;
                continue;
            }
            e->key = e->head.key;
            e->cvec = e->head.cvec != 0;
            for (uint64_t k : e->blocks) e->refs.push_back(part_name(identity_, 'b', k));
            for (uint64_t k : e->check_keys) e->refs.push_back(part_name(identity_, 's', k));
        }
        entries_.push_back(std::move(e));
    }
    // a conversation whose block or state files are gone is gone too; the rest count their parts
    for (size_t i = 0; i < entries_.size();) {
        Entry& e = *entries_[i];
        bool whole = true;
        for (const auto& r : e.refs) whole = whole && parts_.count(r) != 0;
        if (!whole) {
            basalt::log::warn("basalt serve", "conversation cache: %s dropped (a block or state file is missing)",
                              e.name.c_str());
            basalt::platform::remove_file(dir_ + "/" + e.name);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            ++stats_.dropped;
            continue;
        }
        for (const auto& r : e.refs) ++parts_[r].refs;
        ++i;
    }
    open_ = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        gc_locked(kOrphanAge);
        evict_locked();
    }
    thread_ = std::thread([this] { writer(); });
    return true;
}

// ------------------------------------------------------------------------------------------------ matching

ConversationStore::Match ConversationStore::best(const int32_t* prompt, size_t n,
                                                 const std::vector<ConversationImageKey>& images, bool cvec) const {
    Match best;
    if (!open_ || n < 2) return best;
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t best_used = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = *entries_[i];
        if (!e.mine || e.cvec != cvec || e.ids.empty()) continue;
        // the common prefix, in bulk first
        const size_t lim = std::min(e.ids.size(), n - 1);
        size_t common = 0;
        constexpr size_t kChunk = 4096;
        while (common + kChunk <= lim && std::memcmp(e.ids.data() + common, prompt + common, kChunk * 4) == 0) common += kChunk;
        while (common < lim && e.ids[common] == prompt[common]) ++common;
        auto usable = [&](int64_t len) {
            if (len <= 0 || (size_t) len > common) return false;
            // the pictures below `len` must be the same ones at the same places
            size_t j = 0;
            for (const auto& im : images) {
                if (im.start >= len) continue;
                if (j == e.imgs.size() || !(e.imgs[j++] == im)) return false;
            }
            return j == count_imgs_below(e.imgs, len);
        };
        auto consider = [&](int64_t len) {
            if (usable(len) && (len > best.tokens || (len == best.tokens && e.used > best_used))) {
                best = {i, len, e.id};
                best_used = e.used;
            }
        };
        consider((int64_t) e.ids.size());
        for (int64_t c : e.checks) consider(c);
    }
    return best;
}

bool ConversationStore::holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                              bool cvec) const {
    if (!open_) return false;
    const uint64_t key = key_of(ids, images, cvec);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_)
        if (e->mine && e->key == key && e->ids == ids && e->imgs == images && e->cvec == cvec) return true;
    return false;
}

// ------------------------------------------------------------------------------------------------ loading


ConversationStore::Entry* ConversationStore::find_entry_locked(const Match& m) const {
    if (m.entry_id == 0) return nullptr;
    if (m.index < entries_.size() && entries_[m.index]->id == m.entry_id) return entries_[m.index].get();
    for (const auto& e : entries_)
        if (e->id == m.entry_id) return e.get();
    return nullptr;
}

// the entry of `m` as a load reads it; a load counts as a use
bool ConversationStore::load_view(const Match& m, LoadView& v, std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);
    Entry* ep = m.tokens > 0 ? find_entry_locked(m) : nullptr;
    if (ep == nullptr) { error = "conversation store: no such entry"; return false; }
    Entry& e = *ep;
    e.used = ++clock_;
    if (e.job) v.queued = std::shared_ptr<const SavedConversation>(e.job, &e.job->image);
    v.name = e.name;
    v.head = e.head;
    v.table = e.table;
    v.ids = e.ids;
    v.imgs = e.imgs;
    v.checks = e.checks;
    v.check_keys = e.check_keys;
    v.sources = e.sources;
    v.blocks = e.blocks;
    return true;
}

// After a load of conversation file `name` failed: its entry goes, and `bad_part` (a block or state file that did not
// check out, or empty) with every on-disk entry that refers to it.
void ConversationStore::drop_failed_load(const std::string& name, const std::string& bad_part) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!bad_part.empty()) {
        basalt::platform::remove_file(dir_ + "/" + bad_part);
        parts_.erase(bad_part);
    }
    bool dropped_self = false;
    for (size_t i = 0; i < entries_.size();) {
        const Entry& e = *entries_[i];
        const bool is_self = e.name == name && !e.job;
        const bool uses_bad = !bad_part.empty() && !e.job &&
                              std::find(e.refs.begin(), e.refs.end(), bad_part) != e.refs.end();
        if (is_self || uses_bad) {
            if (is_self) dropped_self = true;
            drop_locked(i);
            ++stats_.dropped;
            continue;
        }
        ++i;
    }
    if (!dropped_self) ++stats_.dropped;
    gc_locked(0);
}

uint64_t ConversationStore::load_bytes(const Match& m) const {
    if (m.tokens <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    const Entry* ep = find_entry_locked(m);
    if (ep == nullptr) return 0;
    const Entry& e = *ep;
    if (e.job) return e.job->image.bytes();   // an upper bound for a copy out of the queue
    uint64_t n = (uint64_t) m.tokens * 4 * 3, state = 0;
    for (const Section& s : e.table) {
        if (s.kind >= kGdn && s.kind <= kBlockPos && s.index == kLive) state += s.bytes;
        if (s.kind == kKvRate) {   // the cells up to the match, at most the stored ones
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0 || s.meta[5] < 0)
                continue;
            const int64_t limit = m.tokens <= std::numeric_limits<int64_t>::max() - 4
                                      ? m.tokens + 4
                                      : std::numeric_limits<int64_t>::max();
            const int64_t cells = std::max<int64_t>(0, std::min<int64_t>(limit, s.meta[5]));
            const uint64_t per_cell = (uint64_t) s.meta[0] + (uint64_t) s.meta[1] + (uint64_t) s.meta[2] + (uint64_t) s.meta[3];
            n += per_cell * (uint64_t) cells +
                 (uint64_t) s.meta[4] * (uint64_t) (cells / std::max<int64_t>(1, row_cells_) + 1);
        }
    }
    if (state == 0)   // stored as of a checkpoint: its state file's size
        for (uint64_t k : e.check_keys) {
            auto it = parts_.find(part_name(identity_, 's', k));
            if (it != parts_.end()) state = std::max(state, it->second.bytes);
        }
    return n + state * 3;   // the state at the match, once more as its checkpoint, and the root
}


// ------------------------------------------------------------------------------------------------ writing

namespace {

// The disk keeps a chat's root and the states of its last kTurnStates turn ends; the other checkpoints (a stride inside
// a long prompt, older turn ends) live in RAM only, and a cut at one goes back to the nearest stored state before it.
void keep_stored_checkpoints(std::vector<ConversationCheckpoint>& v) {
    std::vector<size_t> turns;
    for (size_t j = 0; j < v.size(); ++j)
        if (v[j].source == ConversationCheckpoint::kTurnEnd) turns.push_back(j);
    std::sort(turns.begin(), turns.end(), [&](size_t a, size_t b) { return v[a].ids.size() > v[b].ids.size(); });
    if (turns.size() > (size_t) kTurnStates) turns.resize((size_t) kTurnStates);
    std::vector<ConversationCheckpoint> kept;
    for (size_t j = 0; j < v.size(); ++j)
        if (v[j].source == ConversationCheckpoint::kRoot || std::find(turns.begin(), turns.end(), j) != turns.end())
            kept.push_back(std::move(v[j]));
    v = std::move(kept);
}

}  // namespace

bool ConversationStore::put(SavedConversation&& image, uint64_t queue_cap) {
    if (!open_ || image.live.ids.empty() || !image.stage_images.empty()) return false;
    keep_stored_checkpoints(image.checkpoints);
    for (const auto& c : image.checkpoints)
        if (c.ids.size() > image.live.ids.size() || !std::equal(c.ids.begin(), c.ids.end(), image.live.ids.begin()) ||
            c.imgs != imgs_below(image.live.imgs, (int64_t) c.ids.size()) || !c.stage_parts.empty())
            return false;
    // The live end a reply past the last checkpoint: stored as of that checkpoint (the next turn goes on from there; a
    // reply sent back as it was is read again), whose state file then stands in for the live state.
    size_t deepest = 0;
    for (const auto& c : image.checkpoints) deepest = std::max(deepest, c.ids.size());
    if (deepest >= 2 && deepest < image.live.ids.size() && image.live.ids.size() - deepest <= (size_t) kLiveSlack) {
        image.live.ids.resize(deepest);
        image.live.imgs = imgs_below(image.live.imgs, (int64_t) deepest);
        image.live.state_a = {};
        image.live.state_b = {};
        image.live.state_c = {};
        image.live.state_d = {};
        image.live.state_e = {};
    }
    const uint64_t bytes = image.bytes();
    std::lock_guard<std::mutex> lk(mu_);
    if (bytes > queue_cap || queue_bytes_ + writing_bytes_ > queue_cap - bytes) return false;
    auto job = std::make_shared<Job>();
    job->key = key_of(image.live.ids, image.live.imgs, image.cvec);
    job->name = conversation_name(identity_, job->key);
    job->bytes = bytes;
    // the same conversation a turn back: its deepest checkpoint is one this chain holds
    auto held = [&](const std::vector<int32_t>& eids, int64_t len) {
        if ((size_t) len > image.live.ids.size() ||
            std::memcmp(eids.data(), image.live.ids.data(), (size_t) len * 4) != 0) return false;
        if ((size_t) len == image.live.ids.size()) return true;
        for (const auto& c : image.checkpoints) if ((int64_t) c.ids.size() == len) return true;
        return false;
    };
    for (size_t i = 0; i < entries_.size();) {
        Entry& e = *entries_[i];
        int64_t entry_deepest = 0;
        for (int64_t c : e.checks) entry_deepest = std::max(entry_deepest, c);
        const bool same = e.mine && e.key == job->key;
        const bool superseded = e.mine && e.cvec == image.cvec && entry_deepest > 0 && held(e.ids, entry_deepest) &&
                                imgs_below(e.imgs, entry_deepest) == imgs_below(image.live.imgs, entry_deepest);
        if (same || superseded) {
            if (!same) ++stats_.dropped;
            drop_locked(i);   // its block and state files stay until the writer has used them for this one
            continue;
        }
        ++i;
    }
    job->image = std::move(image);
    auto e = std::make_unique<Entry>();
    e->id = ++next_id_;
    e->name = job->name;
    e->key = job->key;
    e->bytes = bytes;
    e->used = ++clock_;
    e->cvec = job->image.cvec;
    e->ids = job->image.live.ids;
    e->imgs = job->image.live.imgs;
    for (const auto& c : job->image.checkpoints) {
        e->checks.push_back((int64_t) c.ids.size());
        e->sources.push_back((uint8_t) c.source);
    }
    e->job = job;
    entries_.push_back(std::move(e));
    queue_.push_back(job);
    queue_bytes_ += bytes;
    cv_.notify_all();
    return true;
}

void ConversationStore::release_locked(const std::vector<std::string>& refs) {
    for (const auto& r : refs) {
        auto it = parts_.find(r);
        if (it != parts_.end() && it->second.refs > 0) --it->second.refs;
    }
}

void ConversationStore::drop_locked(size_t index) {
    Entry& e = *entries_[index];
    if (e.job) {   // queued: it never reaches the disk
        auto it = std::find(queue_.begin(), queue_.end(), e.job);
        if (it != queue_.end()) {
            queue_bytes_ -= (*it)->bytes;
            queue_.erase(it);
        }
        // a write in progress finishes into a file nobody indexes: the writer removes it (see writer)
    } else {
        basalt::platform::remove_file(dir_ + "/" + e.name);
        release_locked(e.refs);
    }
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
}

void ConversationStore::gc_locked(int64_t min_age) {
    const int64_t now = min_age > 0 ? basalt::platform::file_time_now() : 0;
    for (auto it = parts_.begin(); it != parts_.end();) {
        if (it->second.refs > 0 || (min_age > 0 && now - it->second.mtime < min_age)) { ++it; continue; }
        const std::string path = dir_ + "/" + it->first;
        uint64_t bytes = 0;
        if (basalt::platform::remove_file(path) || !basalt::platform::file_size(path, bytes)) it = parts_.erase(it);
        else ++it;   // open somewhere (a read in progress): the next pass
    }
}

void ConversationStore::evict_locked() {
    auto total = [&]() {
        uint64_t t = 0;
        for (const auto& e : entries_)
            if (!e->job) t += e->bytes;
        for (const auto& [n, p] : parts_) t += p.bytes;
        return t;
    };
    uint64_t have = total();
    if (have > budget_) {   // what nobody uses goes first
        gc_locked(0);
        have = total();
    }
    while (have > budget_) {
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i]->job && (victim == SIZE_MAX || entries_[i]->used < entries_[victim]->used)) victim = i;
        if (victim == SIZE_MAX) break;
        drop_locked(victim);
        gc_locked(0);
        ++stats_.evicted;
        have = total();
    }
}

void ConversationStore::writer() {
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;   // stop_ with nothing left
            job = std::move(queue_.front());
            queue_.pop_front();
            queue_bytes_ -= job->bytes;
            writing_bytes_ = job->bytes;
            busy_ = true;
        }
        std::string why;
        uint64_t wrote = 0, whole = 0;
        const uint64_t free_bytes = basalt::platform::disk_free_bytes(dir_);
        const bool room = free_bytes >= kSpaceFloor && job->bytes <= free_bytes - kSpaceFloor;
        const bool ok = room && write_job(*job, wrote, whole, why);
        if (!room)
            basalt::log::warn("basalt serve", "conversation cache: %s has %.1f GiB free, not written (%.1f GiB "
                              "image, %.0f GiB kept free)", dir_.c_str(), (double) free_bytes / 1073741824.0,
                              (double) job->bytes / 1073741824.0, (double) kSpaceFloor / 1073741824.0);
        else if (!ok)
            basalt::log::warn("basalt serve", "conversation cache: %s", why.c_str());
        std::lock_guard<std::mutex> lk(mu_);
        writing_bytes_ = 0;
        busy_ = false;
        stats_.written_bytes += wrote;
        Entry* mine = nullptr;
        for (auto& e : entries_) if (e->job == job) mine = e.get();
        if (mine == nullptr) {
            // dropped while it was being written: the file is nobody's
            if (ok) basalt::platform::remove_file(dir_ + "/" + job->name);
            release_locked(job->held);
        } else if (!ok) {
            for (size_t i = 0; i < entries_.size(); ++i)
                if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
            release_locked(job->held);
            ++stats_.dropped;
        } else {
            // the index switches to the file: header and table as written
            std::string why2;
            ReadFd rf(dir_ + "/" + job->name);
            uint64_t file_bytes = 0;
            std::vector<uint64_t> hashes;
            if (rf.fd >= 0 && basalt::platform::file_size(dir_ + "/" + job->name, file_bytes) &&
                read_index(rf.fd, file_bytes, mine->head, mine->table, hashes, why2)) {
                mine->bytes = file_bytes;
                mine->blocks = job->blocks;
                mine->check_keys = job->check_keys;
                mine->refs = std::move(job->held);
                mine->job.reset();
                ++stats_.written;
                stats_.whole_bytes += whole;
            } else {
                for (size_t i = 0; i < entries_.size(); ++i)
                    if (entries_[i].get() == mine) { entries_.erase(entries_.begin() + (std::ptrdiff_t) i); break; }
                rf.close();
                basalt::platform::remove_file(dir_ + "/" + job->name);
                release_locked(job->held);
                ++stats_.dropped;
            }
        }
        if (queue_.empty()) gc_locked(0);   // between bursts: the files the writes left behind
        evict_locked();
        idle_.notify_all();
    }
}

bool ConversationStore::write_job(Job& job, uint64_t& wrote, uint64_t& whole, std::string& error) {
    const SavedConversation& img = job.image;
    const int64_t n_ids = (int64_t) img.live.ids.size();
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    // each layer's bytes per cell and per pooled row; whole blocks need every layer's buffers to divide evenly
    std::vector<Rate> rates(img.kv.size());
    bool blocky = !img.kv.empty() && kBlockCells % ib == 0;
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKv& kv = img.kv[i];
        const ConversationBuffer* b[4] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale};
        for (int k = 0; k < 4; ++k) {
            rates[i].cell[k] = kv.cells > 0 ? b[k]->size() / (uint64_t) kv.cells : 0;
            if (kv.cells <= 0 || b[k]->size() % (uint64_t) kv.cells) blocky = false;
        }
        rates[i].row = kv.pooled_rows > 0 ? kv.pooled.size() / (uint64_t) kv.pooled_rows : 0;
        if ((kv.pooled_rows > 0 && kv.pooled.size() % (uint64_t) kv.pooled_rows) ||
            (kv.pooled_rows == 0 && kv.pooled.size() != 0))
            blocky = false;
        if (kv.page_size <= 0 || kBlockCells % kv.page_size || kv.cells < n_ids ||
            (kv.pooled_rows > 0 && kv.pooled_rows < n_ids / ib))
            blocky = false;
    }
    const int64_t nb = blocky ? n_ids / kBlockCells : 0;
    const int64_t tail_from = nb * kBlockCells;
    Aligned stage(kStage);
    if (!stage.p) { error = "no write buffer"; return false; }
    // A part file (block or state): named by its prefix and bytes; written unless it is there already.
    auto part = [&](char kind, Srcs& srcs, Header h, uint64_t& key) -> bool {
        number_blocks(srcs);
        std::vector<uint64_t> hashes;
        hash_srcs(srcs, stage, hashes);
        key = content_key(table_of(srcs), hashes, h.prefix_key);
        const std::string name = part_name(identity_, kind, key);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = parts_.find(name);
            if (it != parts_.end()) {   // there (or being written by this job): one more reference
                ++it->second.refs;
                job.held.push_back(name);
                whole += it->second.bytes;
                return true;
            }
            PartFile& p = parts_[name];
            p.refs = 1;
            p.mtime = basalt::platform::file_time_now();
            job.held.push_back(name);
        }
        h.identity = identity_;
        h.key = key;
        h.cvec = img.cvec ? 1 : 0;
        std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
        h.layer_lo = img.layer_lo;
        h.layer_hi = img.layer_hi;
        uint64_t file_bytes = 0;
        if (!write_container(dir_ + "/" + name, h, srcs, &hashes, stage, file_bytes, error)) {
            std::lock_guard<std::mutex> lk(mu_);
            parts_.erase(name);
            job.held.pop_back();
            return false;
        }
        wrote += file_bytes;
        whole += file_bytes;
        std::lock_guard<std::mutex> lk(mu_);
        parts_[name].bytes = file_bytes;
        return true;
    };
    // the K/V blocks below the tail
    job.blocks.clear();
    for (int64_t b = 0; b < nb; ++b) {
        Srcs srcs;
        const int64_t c0 = b * kBlockCells;
        for (size_t i = 0; i < img.kv.size(); ++i) {
            const ConversationKv& kv = img.kv[i];
            const ConversationBuffer* bufs[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
            for (int k = 0; k < 5; ++k) {
                const ConversationBuffer* buf = bufs[k];
                const uint64_t unit = k < 4 ? rates[i].cell[k] : rates[i].row;
                const uint64_t base = unit * (uint64_t) (k < 4 ? c0 : c0 / ib);
                const uint64_t n = unit * (uint64_t) (k < 4 ? kBlockCells : kBlockCells / ib);
                add_kv(srcs, kK + k, (uint32_t) i, n, buf, base);
            }
        }
        Header h;
        std::memset(&h, 0, sizeof h);
        h.file_kind = kBlockFile;
        h.prefix_key = key_of(img.live.ids.data(), (size_t) (c0 + kBlockCells), img.live.imgs, img.cvec);
        h.n_kv = (int64_t) img.kv.size();
        h.block_cells = kBlockCells;
        h.position = b;
        uint64_t key = 0;
        if (!part('b', srcs, h, key)) return false;
        job.blocks.push_back(key);
    }
    // the checkpoints' states
    job.check_keys.clear();
    for (const auto& c : img.checkpoints) {
        Srcs srcs;
        add_state(srcs, c, 0);
        Header h;
        std::memset(&h, 0, sizeof h);
        h.file_kind = kStateFile;
        h.prefix_key = key_of(img.live.ids.data(), c.ids.size(), img.live.imgs, img.cvec);
        h.n_ids = 0;
        h.position = (int64_t) c.ids.size();
        uint64_t key = 0;
        if (!part('s', srcs, h, key)) return false;
        job.check_keys.push_back(key);
    }
    // the conversation file: tokens, pictures, the live state, the checkpoints, the K/V shapes and its tail
    Srcs srcs;
    srcs.reserve(16 + img.checkpoints.size() + img.kv.size() * 7);
    add(srcs, kIds, 0, img.live.ids.size() * 4, [&](uint64_t o, uint8_t* d, uint64_t n) {
        std::memcpy(d, reinterpret_cast<const uint8_t*>(img.live.ids.data()) + o, n); });
    add(srcs, kImgs, 0, img.live.imgs.size() * sizeof(ConversationImageKey), [&](uint64_t o, uint8_t* d, uint64_t n) {
        std::memcpy(d, reinterpret_cast<const uint8_t*>(img.live.imgs.data()) + o, n); });
    bool live_checked = false;   // a checkpoint at the live end: its state file holds the live state
    for (const auto& c : img.checkpoints) live_checked = live_checked || (int64_t) c.ids.size() == n_ids;
    if (!live_checked) add_state(srcs, img.live, kLive);
    for (size_t j = 0; j < img.checkpoints.size(); ++j) {
        Section& s = add(srcs, kCheck, (uint32_t) j, 0, nullptr);
        s.meta[0] = (int64_t) img.checkpoints[j].ids.size();
        s.meta[1] = (int64_t) img.checkpoints[j].imgs.size();
        s.meta[2] = (int64_t) job.check_keys[j];
        s.meta[3] = (int64_t) img.checkpoints[j].source;
    }
    for (size_t i = 0; i < img.kv.size(); ++i) {
        const ConversationKv& kv = img.kv[i];
        Section& s = add(srcs, kKvHead, (uint32_t) i, 0, nullptr);
        const int64_t meta[7] = {kv.format, kv.cells, kv.heads, kv.head_dim, kv.page_size, kv.pooled_rows, kv.idx_dim};
        std::copy(meta, meta + 7, s.meta);
        Section& r = add(srcs, kKvRate, (uint32_t) i, 0, nullptr);
        for (int k = 0; k < 4; ++k) r.meta[k] = (int64_t) rates[i].cell[k];
        r.meta[4] = (int64_t) rates[i].row;
        r.meta[5] = kv.cells;
        const ConversationBuffer* bufs[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
        for (int k = 0; k < 5; ++k) {
            const ConversationBuffer* buf = bufs[k];
            // with no blocks the rates are not needed: the whole buffer is the tail
            const uint64_t base = nb == 0 ? 0 : (k < 4 ? rates[i].cell[k] * (uint64_t) tail_from
                                                       : rates[i].row * (uint64_t) (tail_from / ib));
            const uint64_t n = buf->size() > base ? buf->size() - base : 0;
            add_kv(srcs, kK + k, (uint32_t) i, n, buf, base);
        }
    }
    add(srcs, kRefs, 0, job.blocks.size() * 8, [&](uint64_t o, uint8_t* d, uint64_t n) {
        std::memcpy(d, reinterpret_cast<const uint8_t*>(job.blocks.data()) + o, n); });
    Header h;
    std::memset(&h, 0, sizeof h);
    h.file_kind = kConversationFile;
    h.identity = identity_;
    h.key = job.key;
    std::copy(img.geometry.begin(), img.geometry.end(), h.geometry);
    h.layer_lo = img.layer_lo;
    h.layer_hi = img.layer_hi;
    h.cvec = img.cvec ? 1 : 0;
    h.n_ids = n_ids;
    h.n_imgs = (int64_t) img.live.imgs.size();
    h.n_checks = (int64_t) img.checkpoints.size();
    h.n_kv = (int64_t) img.kv.size();
    h.block_cells = nb > 0 ? kBlockCells : 0;
    h.n_blocks = nb;
    uint64_t conv_bytes = 0;
    if (!write_container(dir_ + "/" + job.name, h, srcs, nullptr, stage, conv_bytes, error)) return false;
    wrote += conv_bytes;
    whole += conv_bytes;
    return true;
}

void ConversationStore::flush() {
    std::unique_lock<std::mutex> lk(mu_);
    idle_.wait(lk, [&] { return queue_.empty() && !busy_; });
}

ConversationStore::Stats ConversationStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.files = 0;
    s.bytes = 0;
    for (const auto& e : entries_)
        if (e->mine) { ++s.files; s.bytes += e->bytes; }
    for (const auto& [n, p] : parts_) s.bytes += p.bytes;
    return s;
}

uint64_t ConversationStore::queued_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_bytes_ + writing_bytes_;
}

bool ConversationStore::fits(uint64_t bytes) const {
    if (!open_) return false;
    const uint64_t queued = queued_bytes(), free_bytes = basalt::platform::disk_free_bytes(dir_);
    const bool room = free_bytes >= kSpaceFloor && queued <= free_bytes - kSpaceFloor &&
                      bytes <= free_bytes - kSpaceFloor - queued;
    if (!room && !full_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: %s has %.1f GiB free, so conversations are not written "
                          "to disk until it has room (%.0f GiB kept free)", dir_.c_str(), (double) free_bytes / 1073741824.0,
                          (double) kSpaceFloor / 1073741824.0);
    else if (room && full_said_.exchange(false))
        basalt::log::info("basalt serve", "conversation cache: %s has room again", dir_.c_str());
    return room;
}

uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed) {
    uint64_t h = seed, size = 0;
    basalt::platform::file_size(path, size);
    h = conversation_store_hash(&size, sizeof size, h);
    const int fd = basalt::platform::open_fd_utf8(path);
    std::vector<uint8_t> buf((size_t) 64 << 10);
    const uint64_t n = std::min<uint64_t>(buf.size(), size);
    for (int i = 0; i < 16 && fd >= 0 && n > 0; ++i) {
        const uint64_t off = (size - n) / 15 * (uint64_t) i;
        if (!basalt::platform::pread_all(fd, buf.data(), n, off)) break;
        h = conversation_store_hash(buf.data(), (size_t) n, h);
    }
    basalt::platform::close_fd(fd);
    return h;
}

}  // namespace basalt::core
