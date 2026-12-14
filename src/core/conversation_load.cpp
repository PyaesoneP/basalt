// src/core/conversation_load.cpp - a stored conversation read back (see conversation_load.hpp).
#include "basalt/core/conversation_load.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>

namespace basalt::core {

using namespace conversation_file;

// ------------------------------------------------------------------------------------------------ the plan

namespace conversation_load {

Cut plan_cut(const std::vector<int64_t>& checks, int64_t tokens) {
    Cut c;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] == tokens) c.live = (int) j;
    int64_t shortest = tokens;
    for (size_t j = 0; j < checks.size(); ++j)
        if (checks[j] < shortest) { shortest = checks[j]; c.root = (int) j; }
    return c;
}

uint64_t kv_part_bytes(uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows, int64_t cells,
                       int64_t rows) {
    if (kind == kPooled) return stored_rows > 0 && rows > 0 ? stored / (uint64_t) stored_rows * (uint64_t) rows : 0;
    if (stored_cells <= 0) return 0;
    return stored / (uint64_t) stored_cells * (uint64_t) cells;
}

const char* kv_layers(const std::vector<Section>& table, const Header& h, int64_t tokens, int64_t row_cells,
                      int64_t tail_from, std::vector<KvLayer>& out) {
    const int64_t P = tokens, ib = std::max<int64_t>(1, row_cells);
    out.clear();
    out.resize((size_t) h.n_kv);
    std::vector<int64_t> kv_cells((size_t) h.n_kv, -1);
    std::vector<uint8_t> rated((size_t) h.n_kv, 0);
    for (const Section& s : table) {
        if (s.kind == kKvHead) {
            if (s.index >= (uint32_t) h.n_kv) return "a K/V layer out of range";
            ConversationKv& k = out[s.index].shape;
            k.format = (int) s.meta[0];
            k.heads = s.meta[2]; k.head_dim = s.meta[3]; k.page_size = s.meta[4]; k.idx_dim = s.meta[6];
            kv_cells[s.index] = s.meta[1];
            if (k.page_size <= 0 || s.meta[1] < tail_from || s.meta[5] < 0 || k.idx_dim < 0 ||
                P > std::numeric_limits<int64_t>::max() - (k.page_size - 1)) {
                return "bad K/V extents";
            }
            k.cells = (P + k.page_size - 1) / k.page_size * k.page_size;
            k.pooled_rows = s.meta[5] > 0 ? P / ib + 1 : 0;
            if (k.cells > s.meta[1] || k.pooled_rows > s.meta[5]) return "K/V shorter than the match";
        } else if (s.kind == kKvRate) {
            if (s.index >= (uint32_t) h.n_kv) return "a K/V layer out of range";
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0)
                return "bad K/V rates";
            Rate& r = out[s.index].rate;
            for (int b = 0; b < 4; ++b) r.cell[b] = (uint64_t) s.meta[b];
            r.row = (uint64_t) s.meta[4];
            rated[s.index] = 1;
        }
    }
    for (int64_t i = 0; i < h.n_kv; ++i)
        if (kv_cells[(size_t) i] < 0 || !rated[(size_t) i]) return "a K/V layer without its shapes";
    for (KvLayer& l : out) {
        for (int b = 0; b < 4; ++b)
            if (!mul_u64(l.rate.cell[b], (uint64_t) l.shape.cells, l.want[(size_t) b])) return "K/V size overflows";
        if (!mul_u64(l.rate.row, (uint64_t) l.shape.pooled_rows, l.want[4])) return "K/V size overflows";
    }
    return nullptr;
}

int64_t blocks_needed(const std::vector<KvLayer>& layers, int64_t n_blocks, int64_t block_cells, int64_t row_cells) {
    const int64_t ib = std::max<int64_t>(1, row_cells);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t c0 = b * block_cells;
        bool needed = false;
        for (const KvLayer& l : layers)
            needed = needed || c0 < l.shape.cells || (l.shape.pooled_rows > 0 && c0 / ib < l.shape.pooled_rows);
        if (!needed) return b;
    }
    return n_blocks;
}

bool block_section_bytes(const Rate& rate, int kind, int64_t block_cells, int64_t row_cells, uint64_t& out) {
    const int64_t ib = std::max<int64_t>(1, row_cells);
    return kind < 4 ? mul_u64(rate.cell[kind], (uint64_t) block_cells, out)
                    : mul_u64(rate.row, (uint64_t) (block_cells / ib), out);
}

bool plan_take(uint64_t unit, int64_t from_unit, int64_t to_unit, uint64_t section_bytes, uint64_t total,
               uint64_t covered, Take& out) {
    out = Take{0, 0, covered};
    if (to_unit <= from_unit || unit == 0) return true;
    uint64_t need = 0, base = 0;
    if (!mul_u64((uint64_t) (to_unit - from_unit), unit, need) || !mul_u64((uint64_t) from_unit, unit, base) ||
        need > section_bytes) {
        return false;
    }
    if (base > total || need > total - base) return false;
    uint64_t next_covered = 0;
    if (!add_u64(covered, need, next_covered) || next_covered > total) return false;
    out = Take{base, need, next_covered};
    return true;
}

namespace {

void copy_state(const ConversationCheckpoint& from, ConversationCheckpoint& to) {
    to.state_a = from.state_a; to.state_b = from.state_b; to.state_c = from.state_c; to.state_d = from.state_d;
    to.state_e = from.state_e;
}

}  // namespace

bool cut_queued(const SavedConversation& src, int64_t tokens, int64_t row_cells, SavedConversation& img,
                std::string& error) {
    const int64_t P = tokens;
    const int64_t n_ids = (int64_t) src.live.ids.size();
    std::vector<int64_t> lens;
    for (const auto& c : src.checkpoints) lens.push_back((int64_t) c.ids.size());
    const Cut cut = plan_cut(lens, P);
    if (P != n_ids && cut.live < 0) { error = "conversation store: no state at the match"; return false; }
    const ConversationCheckpoint& state = cut.live < 0 ? src.live : src.checkpoints[(size_t) cut.live];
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
    const int64_t ib = std::max<int64_t>(1, row_cells);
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
    return true;
}

void cut_checkpoints(SavedConversation& img, ConversationCheckpoint&& root, const Cut& cut,
                     const std::vector<uint8_t>& sources) {
    auto source_of = [&](int j) {
        return j >= 0 && (size_t) j < sources.size() ? (ConversationCheckpoint::Source) sources[(size_t) j]
                                                       : ConversationCheckpoint::kTurnEnd;
    };
    ConversationCheckpoint at;
    root.source = source_of(cut.root);
    at.source = source_of(cut.live);
    if (cut.root >= 0) img.checkpoints.push_back(std::move(root));
    if (cut.live >= 0) {
        at.ids = img.live.ids;
        at.imgs = img.live.imgs;
        copy_state(img.live, at);
        img.checkpoints.push_back(std::move(at));
    }
}

}  // namespace conversation_load

// ------------------------------------------------------------------------------------------------ the read

using namespace conversation_load;

bool ConversationStore::load(const Match& m, SavedConversation& out, std::string& error) {
    LoadView v;
    if (!load_view(m, v, error)) return false;
    const int64_t P = m.tokens;
    SavedConversation img;
    img.live.ids.assign(v.ids.begin(), v.ids.begin() + std::min<size_t>(v.ids.size(), (size_t) P));
    img.live.imgs = imgs_below(v.imgs, P);
    if ((size_t) P != img.live.ids.size()) { error = "conversation store: the match is longer than the image"; return false; }
    uint64_t read = 0;
    if (v.queued ? !cut_queued(*v.queued, P, row_cells_, img, error) : !load_files(v, P, img, read, error)) return false;
    out = std::move(img);
    std::lock_guard<std::mutex> lk(mu_);
    ++stats_.restored;
    stats_.read_bytes += read;
    return true;
}

namespace {

// a file of the read: its name, descriptor and index
struct Opened {
    std::string name;
    std::unique_ptr<ReadFd> rf;
    Header h{};
    std::vector<Section> tab;
    std::vector<uint64_t> hashes;
};

}  // namespace

bool ConversationStore::load_files(const LoadView& v, int64_t P, SavedConversation& img, uint64_t& read,
                                   std::string& error) {
    const std::vector<int32_t>& ids = img.live.ids;
    const std::vector<ConversationImageKey>& imgs = img.live.imgs;
    // the files of the read: the conversation's, then each block and state file it needs
    std::vector<Opened> opened;
    opened.reserve(3 + v.blocks.size());   // no reallocation: parts point into the tables
    auto fail = [&](const std::string& why, size_t bad) {
        for (auto& f : opened) f.rf->close();
        error = "conversation store: " + v.name + ": " + why;
        // a block or state file that does not check out goes, along with every on-disk entry referencing it
        const std::string bad_part = bad != SIZE_MAX && bad > 0 && bad < opened.size() ? opened[bad].name : "";
        if (!bad_part.empty()) error += " (" + bad_part + ")";
        drop_failed_load(v.name, bad_part);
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
    if (!open_file(v.name, kConversationFile, v.head.key)) return fail(error, SIZE_MAX);
    const Header h = opened[0].h;
    if (std::memcmp(&h, &v.head, sizeof h) != 0) return fail("changed on disk", SIZE_MAX);
    const Cut cut = plan_cut(v.checks, P);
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
        const uint64_t prefix = key_of(v.ids.data(), (size_t) prefix_tokens, v.imgs, cvec);
        if (f.h.prefix_key != prefix || f.h.position != position ||
            content_key(f.tab, f.hashes, prefix) != key) {
            error = "its bytes or its tokens do not match its key";
            return false;
        }
        return true;
    };
    // the root, and the state at the match: the live one, and a checkpoint of the chain too
    ConversationCheckpoint root;
    if (cut.root >= 0) {
        root.ids.assign(ids.begin(), ids.begin() + v.checks[(size_t) cut.root]);
        root.imgs = imgs_below(imgs, v.checks[(size_t) cut.root]);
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
        if (!open_part('s', v.check_keys[(size_t) cut.live], v.checks[(size_t) cut.live], v.checks[(size_t) cut.live]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, img.live)) return fail("duplicate state section", opened.size() - 1);
    }
    if (cut.root >= 0) {
        if (!open_part('s', v.check_keys[(size_t) cut.root], v.checks[(size_t) cut.root], v.checks[(size_t) cut.root]))
            return fail(error, opened.size() - 1);
        if (!read_state(opened.size() - 1, 0, root)) return fail("duplicate state section", opened.size() - 1);
    }
    // the K/V: each layer's shapes and rates, then its bytes from the blocks below the tail and from the tail
    const int64_t ib = std::max<int64_t>(1, row_cells_);
    const int64_t B = h.block_cells;
    if (h.n_blocks > 0) {
        if (B <= 0) return fail("blocks of no size", SIZE_MAX);
        if (B % ib != 0 || (int64_t) v.blocks.size() != h.n_blocks) return fail("inconsistent blocks", SIZE_MAX);
        if (h.n_blocks > std::numeric_limits<int64_t>::max() / B) return fail("inconsistent blocks", SIZE_MAX);
    }
    const int64_t tail_from = h.n_blocks > 0 ? h.n_blocks * B : 0;
    if (tail_from > h.n_ids || (size_t) h.n_ids != v.ids.size()) return fail("inconsistent blocks", SIZE_MAX);
    std::vector<KvLayer> layers;
    if (const char* why = kv_layers(opened[0].tab, h, P, row_cells_, tail_from, layers)) return fail(why, SIZE_MAX);
    img.kv.resize((size_t) h.n_kv);
    for (size_t i = 0; i < layers.size(); ++i) img.kv[i] = layers[i].shape;   // no bytes yet: a copy of the shape
    std::vector<std::array<uint64_t, 5>> covered((size_t) h.n_kv, std::array<uint64_t, 5>{0, 0, 0, 0, 0});
    // `kind`'s bytes of layer `i` in [from_unit, to_unit) (cells, or pooled rows) of the destination: the start of a
    // section of `file` that begins at unit `from_unit`
    auto take = [&](size_t file, const Section& s, int64_t i, int kind, int64_t from_unit, int64_t to_unit) -> bool {
        const Rate& r = layers[(size_t) i].rate;
        uint64_t& done = covered[(size_t) i][(size_t) kind];
        Take t;
        if (!plan_take(kind < 4 ? r.cell[kind] : r.row, from_unit, to_unit, s.bytes,
                       layers[(size_t) i].want[(size_t) kind], done, t)) {
            return false;
        }
        if (t.need == 0) return true;
        done = t.covered;
        ConversationKv& k = img.kv[(size_t) i];
        ConversationBuffer* dsts[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        ConversationBuffer* d = dsts[kind];
        const uint64_t base = t.base;
        parts.push_back({file, &s, t.need, [d, base](uint64_t o, const uint8_t* p, uint64_t c) {
                             d->visit(base + o, c, [&](uint8_t* q, size_t m2, size_t at) {
                                 std::memcpy(q, p + (at - base - o), m2);
                                 return true;
                             });
                         }});
        return true;
    };
    const int64_t n_read = blocks_needed(layers, h.n_blocks, B, row_cells_);
    for (int64_t b = 0; b < n_read; ++b) {
        const int64_t c0 = b * B;
        if (!open_part('b', v.blocks[(size_t) b], (b + 1) * B, b)) return fail(error, opened.size() - 1);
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
            uint64_t expect = 0;
            const bool ok = block_section_bytes(layers[(size_t) i].rate, kind, B, row_cells_, expect) &&
                            s.bytes == expect &&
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
        if (covered[(size_t) i] != layers[(size_t) i].want) return fail("K/V sections do not cover the match", SIZE_MAX);
    for (int64_t i = 0; i < h.n_kv; ++i) {
        ConversationKv& k = img.kv[(size_t) i];
        ConversationBuffer* dsts[5] = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
        for (int kind = 0; kind < 5; ++kind) dsts[kind]->resize_for_overwrite(layers[(size_t) i].want[(size_t) kind]);
    }
    size_t bad = SIZE_MAX;
    std::vector<Source> sources;
    for (const auto& f : opened) sources.push_back({f.rf->fd, &f.hashes});
    if (!read_parts(sources, parts, read, error, bad, read_bufs_)) return fail(error, bad);
    cut_checkpoints(img, std::move(root), cut, v.sources);
    for (auto& f : opened) {
        f.rf->close();
        basalt::platform::touch_file(dir_ + "/" + f.name);
    }
    return true;
}

}  // namespace basalt::core
