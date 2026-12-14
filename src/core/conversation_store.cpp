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

uint64_t key_of(const int32_t* ids, size_t n, const std::vector<ConversationImageKey>& imgs, bool cvec) {
    uint64_t h = conversation_store_hash(ids, n * sizeof(int32_t), cvec ? 1 : 2);
    for (const auto& k : imgs) {
        if (k.start >= (int64_t) n) continue;
        h = conversation_store_hash(&k.start, sizeof k.start, h);
        h = conversation_store_hash(&k.hash, sizeof k.hash, h);
    }
    return h;
}

uint64_t key_of(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec) {
    return key_of(ids.data(), ids.size(), imgs, cvec);
}

// the images of `all` that start before `tokens`
std::vector<ConversationImageKey> imgs_below(const std::vector<ConversationImageKey>& all, int64_t tokens) {
    std::vector<ConversationImageKey> v;
    for (const auto& k : all) if (k.start < tokens) v.push_back(k);
    return v;
}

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

// the K/V shapes a conversation file records: a layer's bytes per cell (k, v and their scales) and per pooled row
struct Rate {
    uint64_t cell[4] = {0, 0, 0, 0};
    uint64_t row = 0;
};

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

namespace {

// What a cut at `tokens` reads: the state there (a checkpoint's ordinal, else -1: the stored live state), the
// K/V up to it and the chain's root (the shortest checkpoint, the end of the system prompt in practice: a new chat or
// an edited history goes on from it).  The checkpoints between stay on disk for the prompts that match them.
struct Cut {
    int live = -1;
    int root = -1;
};

Cut plan_cut(const std::vector<int64_t>& checks, int64_t tokens) {
    Cut c;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] == tokens) c.live = (int) j;
    int64_t shortest = tokens;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] < shortest) { shortest = checks[j]; c.root = (int) j; }
    return c;
}

// bytes of a K/V buffer for `cells` cells (data and scales scale with the cells; pooled rows with the stored row width)
uint64_t kv_part_bytes(uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows, int64_t cells,
                       int64_t rows) {
    if (kind == kPooled) return stored_rows > 0 && rows > 0 ? stored / (uint64_t) stored_rows * (uint64_t) rows : 0;
    if (stored_cells <= 0) return 0;
    return stored / (uint64_t) stored_cells * (uint64_t) cells;
}

}  // namespace

ConversationStore::Entry* ConversationStore::find_entry_locked(const Match& m) const {
    if (m.entry_id == 0) return nullptr;
    if (m.index < entries_.size() && entries_[m.index]->id == m.entry_id) return entries_[m.index].get();
    for (const auto& e : entries_)
        if (e->id == m.entry_id) return e.get();
    return nullptr;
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

bool ConversationStore::load(const Match& m, SavedConversation& out, std::string& error) {
    std::shared_ptr<Job> job;
    std::string name;
    Header head{};
    std::vector<Section> table;
    std::vector<int32_t> all_ids, ids;
    std::vector<ConversationImageKey> all_imgs, imgs;
    std::vector<int64_t> checks;
    std::vector<uint64_t> check_keys, blocks;
    std::vector<uint8_t> kinds;
    {
        std::lock_guard<std::mutex> lk(mu_);
        Entry* ep = m.tokens > 0 ? find_entry_locked(m) : nullptr;
        if (ep == nullptr) { error = "conversation store: no such entry"; return false; }
        Entry& e = *ep;
        e.used = ++clock_;
        job = e.job;
        name = e.name;
        head = e.head;
        table = e.table;
        all_ids = e.ids;
        all_imgs = e.imgs;
        checks = e.checks;
        check_keys = e.check_keys;
        kinds = e.sources;
        blocks = e.blocks;
    }
    ids.assign(all_ids.begin(), all_ids.begin() + std::min<size_t>(all_ids.size(), (size_t) m.tokens));
    imgs = imgs_below(all_imgs, m.tokens);
    const int64_t P = m.tokens;
    if ((size_t) P != ids.size()) { error = "conversation store: the match is longer than the image"; return false; }
    SavedConversation img;
    img.live.ids = ids;
    img.live.imgs = imgs;
    if (job) {
        // still queued: the parts come out of the image in RAM (the writer only reads it too)
        const SavedConversation& src = job->image;
        const int64_t n_ids = (int64_t) src.live.ids.size();
        std::vector<int64_t> lens;
        for (const auto& c : src.checkpoints) lens.push_back((int64_t) c.ids.size());
        const Cut cut = plan_cut(lens, P);
        if (P != n_ids && cut.live < 0) { error = "conversation store: no state at the match"; return false; }
        const ConversationCheckpoint& state = cut.live < 0 ? src.live : src.checkpoints[(size_t) cut.live];
        auto copy_state = [&](const ConversationCheckpoint& from, ConversationCheckpoint& to) {
            to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d; to.state_e = from.state_e;
        };
        copy_state(state, img.live);
        img.geometry = src.geometry;
        img.layer_lo = src.layer_lo;
        img.layer_hi = src.layer_hi;
        img.cvec = src.cvec;
        if (cut.root >= 0) {
            ConversationCheckpoint root = src.checkpoints[(size_t) cut.root];
            root.used = 0;
            img.checkpoints.push_back(std::move(root));
        }
        if (cut.live >= 0) {
            ConversationCheckpoint at;
            at.ids = img.live.ids;
            at.imgs = img.live.imgs;
            at.source = state.source;
            copy_state(state, at);
            img.checkpoints.push_back(std::move(at));
        }
        const int64_t ib = std::max<int64_t>(1, row_cells_);
        for (const ConversationKv& kv : src.kv) {
            ConversationKv k;
            k.format = kv.format; k.heads = kv.heads; k.head_dim = kv.head_dim; k.page_size = kv.page_size;
            k.idx_dim = kv.idx_dim;
            if (kv.page_size > 0 && P > std::numeric_limits<int64_t>::max() - (kv.page_size - 1)) {
                error = "conversation store: K/V cell count overflows";
                return false;
            }
            k.cells = kv.page_size > 0 ? (P + kv.page_size - 1) / kv.page_size * kv.page_size : 0;
            k.pooled_rows = kv.pooled_rows > 0 ? P / ib + 1 : 0;
            const ConversationBuffer* from[5] = {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
            ConversationBuffer* to[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (int b = 0; b < 5; ++b) {
                const uint64_t n = kv_part_bytes((uint32_t) (kK + b), from[b]->size(), kv.cells, kv.pooled_rows,
                                                 k.cells, k.pooled_rows);
                if (n > from[b]->size()) { error = "conversation store: K/V shorter than the match"; return false; }
                to[b]->resize_for_overwrite(n);
                to[b]->visit(0, n, [&](uint8_t* p, size_t c, size_t at) { return from[b]->read(p, at, c); });
            }
            img.kv.push_back(std::move(k));
        }
        out = std::move(img);
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.restored;
        return true;
    }
    // the files of the read: the conversation's, then each block and state file it needs
    struct Opened {
        std::string name;
        std::unique_ptr<ReadFd> rf;
        Header h{};
        std::vector<Section> tab;
        std::vector<uint64_t> hashes;
    };
    std::vector<Opened> opened;
    opened.reserve(3 + blocks.size());   // no reallocation: parts point into the tables
    auto fail = [&](const std::string& why, size_t bad) {
        for (auto& f : opened) f.rf->close();
        error = "conversation store: " + name + ": " + why;
        std::lock_guard<std::mutex> lk(mu_);
        std::string bad_part;
        if (bad != SIZE_MAX && bad > 0 && bad < opened.size()) {
            // a block or state file that does not check out goes, along with every on-disk entry referencing it
            bad_part = opened[bad].name;
            basalt::platform::remove_file(dir_ + "/" + bad_part);
            parts_.erase(bad_part);
            error += " (" + bad_part + ")";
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
        return false;
    };
    auto open_file = [&](const std::string& fname, uint32_t kind, uint64_t key) -> bool {
        Opened f;
        f.name = fname;
        const std::string path = dir_ + "/" + fname;
        f.rf = std::make_unique<ReadFd>(path);
        uint64_t file_bytes = 0;
        std::string why;
        const bool ok = f.rf->fd >= 0 && basalt::platform::file_size(path, file_bytes) &&
                        read_index(f.rf->fd, file_bytes, f.h, f.tab, f.hashes, why) && f.h.identity == identity_ &&
                        f.h.file_kind == kind && f.h.key == key;
        opened.push_back(std::move(f));
        if (!ok) error = why.empty() ? "a file of the read does not check out" : why;
        return ok;
    };
    if (!open_file(name, kConversationFile, head.key)) return fail(error, SIZE_MAX);
    const Header h = opened[0].h;
    if (std::memcmp(&h, &head, sizeof h) != 0) return fail("changed on disk", SIZE_MAX);
    const Cut cut = plan_cut(checks, P);
    if (P != h.n_ids && cut.live < 0) return fail("no state at the match", SIZE_MAX);
    std::copy(std::begin(h.geometry), std::end(h.geometry), img.geometry.begin());
    img.layer_lo = h.layer_lo;
    img.layer_hi = h.layer_hi;
    img.cvec = h.cvec != 0;
    const bool cvec = h.cvec != 0;
    // a block or state file checks out against the token prefix it belongs to as well as its bytes
    auto open_part = [&](char kind, uint64_t key, int64_t prefix_tokens, int64_t position) -> bool {
        if (!open_file(part_name(identity_, kind, key), kind == 'b' ? kBlockFile : kStateFile, key)) return false;
        const Opened& f = opened.back();
        const uint64_t prefix = key_of(all_ids.data(), (size_t) prefix_tokens, all_imgs, cvec);
        if (f.h.prefix_key != prefix || f.h.position != position ||
            content_key(f.tab, f.hashes, prefix) != key) {
            error = "its bytes or its tokens do not match its key";
            return false;
        }
        return true;
    };
    // the root, and the state at the match: the live one, and a checkpoint of the chain too
    ConversationCheckpoint root, at;
    if (cut.root >= 0) {
        root.ids.assign(ids.begin(), ids.begin() + checks[(size_t) cut.root]);
        root.imgs = imgs_below(imgs, checks[(size_t) cut.root]);
    }
    std::vector<Part> parts;
    auto state_field = [](ConversationCheckpoint& c, uint32_t kind) -> CheckpointBytes& {
        switch (kind) {
            case kGdn: return c.state_a;
            case kPle: return c.state_b;
            case kTails: return c.state_c;
            case kDead: return c.state_d;
            default: return c.state_e;
        }
    };
    auto read_state = [&](size_t file, uint32_t index, ConversationCheckpoint& c) -> bool {
        uint8_t seen = 0;
        for (const Section& s : opened[file].tab) {
            if (s.kind < kGdn || s.kind > kBlockPos || s.index != index) continue;
            const uint8_t bit = (uint8_t) (1u << (s.kind - kGdn));
            if (seen & bit) return false;
            seen |= bit;
            CheckpointBytes& d = state_field(c, s.kind);
            d.resize(s.bytes);
            parts.push_back({file, &s, s.bytes, [&d](uint64_t o, const uint8_t* p, uint64_t n) { std::memcpy(d.data() + o, p, n); }});
        }
        return true;
    };
    if (cut.live < 0) {
        bool live = false;
        for (const Section& s : opened[0].tab) live = live || (s.kind >= kGdn && s.kind <= kBlockPos && s.index == kLive);
        if (!live) return fail("no state at the match", SIZE_MAX);
        if (!read_state(0, kLive, img.live)) return fail("duplicate state section", SIZE_MAX);
    }
    else {
        if (!open_part('s', check_keys[(size_t) cut.live], checks[(size_t) cut.live], checks[(size_t) cut.live]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, img.live)) return fail("duplicate state section", opened.size() - 1);
    }
    if (cut.root >= 0) {
        if (!open_part('s', check_keys[(size_t) cut.root], checks[(size_t) cut.root], checks[(size_t) cut.root]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, root)) return fail("duplicate state section", opened.size() - 1);
    }
    // the K/V: each layer's shapes and rates, then its bytes from the blocks below the tail and from the tail
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    const int64_t B = h.block_cells;
    if (h.n_blocks > 0) {
        if (B <= 0) return fail("blocks of no size", SIZE_MAX);
        if (B % ib != 0 || (int64_t) blocks.size() != h.n_blocks) return fail("inconsistent blocks", SIZE_MAX);
        if (h.n_blocks > std::numeric_limits<int64_t>::max() / B) return fail("inconsistent blocks", SIZE_MAX);
    }
    const int64_t tail_from = h.n_blocks > 0 ? h.n_blocks * B : 0;
    if (tail_from > h.n_ids || (size_t) h.n_ids != all_ids.size()) return fail("inconsistent blocks", SIZE_MAX);
    img.kv.resize((size_t) h.n_kv);
    std::vector<int64_t> kv_cells((size_t) h.n_kv, -1), kv_rows((size_t) h.n_kv, -1);
    std::vector<Rate> rates((size_t) h.n_kv);
    std::vector<uint8_t> rated((size_t) h.n_kv, 0);
    for (const Section& s : opened[0].tab) {
        if (s.kind == kKvHead) {
            if (s.index >= (uint32_t) h.n_kv) return fail("a K/V layer out of range", SIZE_MAX);
            ConversationKv& k = img.kv[s.index];
            k.format = (int) s.meta[0];
            k.heads = s.meta[2]; k.head_dim = s.meta[3]; k.page_size = s.meta[4]; k.idx_dim = s.meta[6];
            kv_cells[s.index] = s.meta[1];
            kv_rows[s.index] = s.meta[5];
            if (k.page_size <= 0 || s.meta[1] < tail_from || s.meta[5] < 0 || k.idx_dim < 0 ||
                P > std::numeric_limits<int64_t>::max() - (k.page_size - 1)) {
                return fail("bad K/V extents", SIZE_MAX);
            }
            k.cells = (P + k.page_size - 1) / k.page_size * k.page_size;
            k.pooled_rows = s.meta[5] > 0 ? P / ib + 1 : 0;
            if (k.cells > s.meta[1] || k.pooled_rows > s.meta[5]) return fail("K/V shorter than the match", SIZE_MAX);
        } else if (s.kind == kKvRate) {
            if (s.index >= (uint32_t) h.n_kv) return fail("a K/V layer out of range", SIZE_MAX);
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0)
                return fail("bad K/V rates", SIZE_MAX);
            Rate& r = rates[s.index];
            for (int b = 0; b < 4; ++b) r.cell[b] = (uint64_t) s.meta[b];
            r.row = (uint64_t) s.meta[4];
            rated[s.index] = 1;
        }
    }
    for (int64_t i = 0; i < h.n_kv; ++i)
        if (kv_cells[(size_t) i] < 0 || !rated[(size_t) i]) return fail("a K/V layer without its shapes", SIZE_MAX);
    // Compute destination buffer sizes and validate every block/tail section before allocating K/V buffers.
    std::vector<std::array<ConversationBuffer*, 5>> dsts((size_t) h.n_kv);
    std::vector<std::array<uint64_t, 5>> want_bytes((size_t) h.n_kv);
    std::vector<std::array<uint64_t, 5>> covered_bytes((size_t) h.n_kv);
    for (int64_t i = 0; i < h.n_kv; ++i) {
        ConversationKv& k = img.kv[(size_t) i];
        const Rate& r = rates[(size_t) i];
        dsts[(size_t) i] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        covered_bytes[(size_t) i] = {0, 0, 0, 0, 0};
        for (int b = 0; b < 4; ++b) {
            if (!mul_u64(r.cell[b], (uint64_t) k.cells, want_bytes[(size_t) i][(size_t) b]))
                return fail("K/V size overflows", SIZE_MAX);
        }
        if (!mul_u64(r.row, (uint64_t) k.pooled_rows, want_bytes[(size_t) i][4]))
            return fail("K/V size overflows", SIZE_MAX);
    }
    // `kind`'s bytes of layer `i` in [from_unit, to_unit) (cells, or pooled rows) of the destination: the start of a
    // section of `file` that begins at unit `from_unit`
    auto take = [&](size_t file, const Section& s, int64_t i, int kind, int64_t from_unit, int64_t to_unit) -> bool {
        const Rate& r = rates[(size_t) i];
        const uint64_t unit = kind < 4 ? r.cell[kind] : r.row;
        if (to_unit <= from_unit || unit == 0) return true;
        uint64_t need = 0, base = 0;
        if (!mul_u64((uint64_t) (to_unit - from_unit), unit, need) ||
            !mul_u64((uint64_t) from_unit, unit, base) || need > s.bytes) {
            return false;
        }
        const uint64_t total = want_bytes[(size_t) i][(size_t) kind];
        if (base > total || need > total - base) return false;
        uint64_t next_covered = 0;
        if (!add_u64(covered_bytes[(size_t) i][(size_t) kind], need, next_covered) || next_covered > total) return false;
        covered_bytes[(size_t) i][(size_t) kind] = next_covered;
        ConversationBuffer* d = dsts[(size_t) i][(size_t) kind];
        parts.push_back({file, &s, need, [d, base](uint64_t o, const uint8_t* p, uint64_t c) {
                             d->visit(base + o, c, [&](uint8_t* q, size_t m2, size_t at) {
                                 std::memcpy(q, p + (at - base - o), m2);
                                 return true;
                             });
                         }});
        return true;
    };
    for (int64_t b = 0; b < h.n_blocks; ++b) {
        // whether the match reaches into this block (cells, or the pooled row past the last whole one)
        const int64_t c0 = b * B;
        bool needed = false;
        for (int64_t i = 0; i < h.n_kv; ++i) {
            const ConversationKv& k = img.kv[(size_t) i];
            needed = needed || c0 < k.cells || (k.pooled_rows > 0 && c0 / ib < k.pooled_rows);
        }
        if (!needed) break;
        if (!open_part('b', blocks[(size_t) b], (b + 1) * B, b)) return fail(error, opened.size() - 1);
        const size_t file = opened.size() - 1;
        const Opened& f = opened[file];
        if (f.h.n_kv != h.n_kv || f.h.block_cells != B) return fail("a block of another shape", file);
        std::vector<uint8_t> seen_block((size_t) h.n_kv, 0);
        for (const Section& s : f.tab) {
            if (s.kind < kK || s.kind > kPooled || s.index >= (uint32_t) h.n_kv) return fail("a block of another shape", file);
            const int64_t i = s.index;
            const int kind = (int) (s.kind - kK);
            const uint8_t bit = (uint8_t) (1u << kind);
            if (seen_block[(size_t) i] & bit) return fail("a block of another shape", file);
            seen_block[(size_t) i] |= bit;
            const ConversationKv& k = img.kv[(size_t) i];
            const Rate& r = rates[(size_t) i];
            uint64_t expect = 0;
            const bool expect_ok = kind < 4 ? mul_u64(r.cell[kind], (uint64_t) B, expect)
                                            : mul_u64(r.row, (uint64_t) (B / ib), expect);
            const bool ok = expect_ok && s.bytes == expect &&
                            (kind < 4 ? take(file, s, i, kind, c0, std::min<int64_t>(k.cells, c0 + B))
                                      : take(file, s, i, kind, c0 / ib, std::min<int64_t>(k.pooled_rows, (c0 + B) / ib)));
            if (!ok) return fail("a block of another shape", file);
        }
    }
    std::vector<uint8_t> seen_tail((size_t) h.n_kv, 0);
    for (const Section& s : opened[0].tab) {
        if (s.kind < kK || s.kind > kPooled) continue;
        if (s.index >= (uint32_t) h.n_kv) return fail("K/V data before its layer", SIZE_MAX);
        const int64_t i = s.index;
        const int kind = (int) (s.kind - kK);
        const uint8_t bit = (uint8_t) (1u << kind);
        if (seen_tail[(size_t) i] & bit) return fail("K/V sizes do not line up", SIZE_MAX);
        seen_tail[(size_t) i] |= bit;
        const ConversationKv& k = img.kv[(size_t) i];
        const bool ok = kind < 4 ? take(0, s, i, kind, tail_from, k.cells) : take(0, s, i, kind, tail_from / ib, k.pooled_rows);
        if (!ok) return fail("K/V sizes do not line up", SIZE_MAX);
    }
    for (int64_t i = 0; i < h.n_kv; ++i)
        for (int kind = 0; kind < 5; ++kind)
            if (covered_bytes[(size_t) i][(size_t) kind] != want_bytes[(size_t) i][(size_t) kind])
                return fail("K/V sections do not cover the match", SIZE_MAX);
    for (int64_t i = 0; i < h.n_kv; ++i)
        for (int kind = 0; kind < 5; ++kind)
            dsts[(size_t) i][(size_t) kind]->resize_for_overwrite(want_bytes[(size_t) i][(size_t) kind]);
    uint64_t read = 0;
    size_t bad = SIZE_MAX;
    std::vector<Source> sources;
    for (const auto& f : opened) sources.push_back({f.rf->fd, &f.hashes});
    if (!read_parts(sources, parts, read, error, bad, read_bufs_)) return fail(error, bad);
    auto source_of = [&](int j) {
        return j >= 0 && (size_t) j < kinds.size() ? (ConversationCheckpoint::Source) kinds[(size_t) j]
                                                      : ConversationCheckpoint::kTurnEnd;
    };
    root.source = source_of(cut.root);
    at.source = source_of(cut.live);
    if (cut.root >= 0) img.checkpoints.push_back(std::move(root));
    if (cut.live >= 0) {
        at.ids = img.live.ids;
        at.imgs = img.live.imgs;
        at.state_a = img.live.state_a; at.state_b = img.live.state_b; at.state_c = img.live.state_c; at.state_d = img.live.state_d;
        at.state_e = img.live.state_e;
        img.checkpoints.push_back(std::move(at));
    }
    out = std::move(img);
    for (auto& f : opened) {
        f.rf->close();
        basalt::platform::touch_file(dir_ + "/" + f.name);
    }
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.restored;
    stats_.read_bytes += read;
    return true;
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
