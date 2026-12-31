// tests/models/qwen4exp/next/read_test.cpp - how the Qwen4 family reads a prompt in chunks: the sizes it is cut into, a
// chunk's rows sorted by expert, its buffers, the order of its programs, and the pictures among its rows.
#include "basalt/ggml/ggml.h"
#include "models/qwen4exp/next/calc/expert_rows.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/calc/pictures.hpp"
#include "models/qwen4exp/next/calc/read.hpp"
#include "models/qwen4exp/next/calc/read_sizes.hpp"
#include "models/qwen4exp/next/calc/settings.hpp"
#include "models/qwen4exp/next/calc/state.hpp"
#include "models/qwen4exp/next/calc/weights.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/calc/memory.hpp"
#include "tiny.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::qwen4exp;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok && ++failures <= 30) std::printf("FAIL %s\n", what.c_str());
}

Settings given(int64_t chunk = -1, int64_t group = 65536) {
    Flags f;
    f.max_context = 131072, f.kv = "int8", f.spec = 2, f.prefill = chunk < 0 ? "auto" : std::to_string(chunk), f.prefill_layer_major = group;
    return read_flags(f, tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec);
}

void chunks() {
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const auto with = [&](const char* text) {
        Flags f;
        f.max_context = 131072, f.prefill = text;
        return read_flags(f, s);
    };
    check(with("auto").read_rows == -1 && with("auto").read_most == kMostReadRows, "as many rows as fit");
    check(with("auto:8192").read_rows == -1 && with("auto:8192").read_most == 8192, "at most so many of them");
    check(with("1792").read_rows == 1792 && with("0").read_rows == 0, "or so many, or windows");
    for (const char* text : {"", "auto:", "auto:0", "12k", "-1", "40000", "none"}) check(!with(text).refusal.empty(), std::string("no such chunk: ") + text);
}

void sorting() {
    std::mt19937 rng(11);
    const int used = 10, experts = 64;
    for (int round = 0; round < 50; ++round) {
        const int rows = 1 + (int) (rng() % 300);
        std::vector<int32_t> ids, some((size_t) experts);
        std::iota(some.begin(), some.end(), 0);
        for (int r = 0; r < rows; ++r) {
            std::shuffle(some.begin(), some.end(), rng);
            ids.insert(ids.end(), some.begin(), some.begin() + used);
        }
        std::vector<int32_t> pair_at(ids.size()), row_of(ids.size());
        const std::vector<ExpertRows> list = rows_by_expert(ids.data(), rows, used, experts, pair_at.data(), row_of.data());
        int at = 0, before = -1;
        for (const ExpertRows& e : list) {
            check(e.expert > before && e.first == at && e.count > 0 && e.count <= rows, "the experts in order, their pairs one after another");
            before = e.expert, at += e.count;
        }
        check(at == rows * used, "every pair has a place");
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto e = std::find_if(list.begin(), list.end(), [&](const ExpertRows& x) { return x.expert == ids[i]; });
            check(e != list.end() && pair_at[i] >= e->first && pair_at[i] < e->first + e->count && row_of[(size_t) pair_at[i]] == (int) i / used,
                  "a pair lies among its expert's, its row there");
        }
        const int most = rows + (int) (rng() % 500);
        size_t next = 0;
        std::vector<int64_t> entry;   // some experts are in a slot, others of the ring's no row asked for
        int64_t fed = 100;
        for (size_t i = 0; i < list.size(); ++i) fed += 1 + (int64_t) (rng() % 9), entry.push_back(rng() % 4 == 0 ? -1 : fed);
        for (const ExpertBatch& b : expert_batches(list, entry, most, 16, 24)) {
            int64_t from = 0, upto = 0;
            for (size_t i = b.first; i < b.last; ++i)
                if (entry[i] >= 0) from = upto > 0 ? from : entry[i], upto = entry[i] + 1;
            check(b.from == from && b.upto == upto && upto - from <= 24, "a batch's entries fit in the ring");
            int pairs = 0;
            for (size_t i = b.first; i < b.last; ++i) pairs += list[i].count;
            check(b.first == next && b.last > b.first && b.last - b.first <= 16 && b.pairs == pairs && pairs <= most && b.first_pair == list[b.first].first,
                  "a batch follows the one before, within its bounds");
            next = b.last;
        }
        check(next == list.size(), "every expert is in a batch");
        ids.back() = experts;
        check(rows_by_expert(ids.data(), rows, used, experts, pair_at.data(), row_of.data()).empty(), "an id that is no expert's");
    }
}

void sizes() {
    constexpr uint64_t kFar = 100ull << 30;   // of experts on the drive alone
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const Settings set = given();
    const uint64_t layer = (uint64_t) (s.experts + 1) * s.max_blob;
    for (const uint64_t tier : {0ull, 600ull << 20, 2ull << 30, 4ull << 30, 8ull << 30})
        for (const int64_t n : {65, 300, 2000, 5000, 20000, 60000, 130000}) {
            const ReadSizes z = read_sizes(s, set, n, tier, kFar);
            const std::string at = std::to_string(n) + " rows, " + std::to_string(tier >> 20) + " MiB";
            check(z.rows > 0 || tier < 1ull << 30, "chunks fit: " + at);
            if (z.rows == 0) continue;
            check(z.bytes() <= tier * 85 / 100, "what is lent stays within the tier's share: " + at);
            check(z.ring % next::kAlign == 0, "the buffers after the ring are as aligned as it is: " + at);
            check(z.rows % 256 == 0 && z.group >= z.rows && z.group <= std::max<int64_t>(z.rows, set.read_group), "a chunk's and a group's rows: " + at);
            check(z.chunks == 1 || (z.ring >= layer && (int64_t) z.chunks * z.rows >= z.group), "a layer's experts stay for all of a group's chunks: " + at);
            check(z.buffers == next::measure([&](next::Cursor& c) { (void) lay_read(s, set, z.rows, z.group, z.chunks > 1, c); }), "the buffers' bytes: " + at);
        }
    check(read_sizes(s, set, 300, 4ull << 30, kFar).chunks == 1 && read_sizes(s, set, 300, 4ull << 30, kFar).rows == 512, "a short prompt is one chunk of its own size");
    check(read_sizes(s, set, 60000, 4ull << 30, kFar).chunks > 1, "a long one is several");
    check(read_sizes(s, given(0), 5000, 4ull << 30, kFar).rows == 0, "--prefill 0: none");
    const ReadSizes cut = read_sizes(s, given(1000), 5000, 4ull << 30, kFar), even = read_sizes(s, given(1792), 8999, 4ull << 30, kFar);
    check(cut.rows == 1024 && cut.chunks == 5, "--prefill N: chunks of N, in whole blocks");
    check(even.rows == 1536 && even.chunks == 6, "and even ones, so that the last is no sliver");
    check(read_sizes(s, given(-1, 0), 60000, 4ull << 30, kFar).chunks == 1, "--prefill-layer-major 0: a chunk at a time");
    const ReadSizes ram = read_sizes(s, set, 19119, 4ull << 30, 1ull << 30);
    check(ram.rows == 6400 && ram.chunks == 1 && ram.group == ram.rows, "with nearly every expert in RAM a chunk is a group of its own");
    check(read_sizes(s, set, 7000, 4ull << 30, 1ull << 30).rows == 3584, "and they are even");
    check(read_sizes(s, set, 300, 4ull << 30, 1ull << 30).rows == 512, "a short prompt stays one chunk");
    check(read_sizes(s, given(9728), 19119, 4ull << 30, 1ull << 30).rows == 9728, "--prefill N goes for these too");
}

struct Order {
    std::vector<int> signals, waits;
    int launches = 0, copies = 0;
};
Order order(const next::Program& p, int stream) {
    Order o;
    for (const next::Step& s : p) {
        if (s.stream != stream) continue;
        if (s.op == next::Op::Signal) o.signals.push_back(s.event);
        if (s.op == next::Op::Wait) o.waits.push_back(s.event);
        o.launches += s.op == next::Op::Launch, o.copies += s.op == next::Op::Copy;
    }
    return o;
}
int64_t launches_of(const next::Program& p, const std::string& name) {
    return std::count_if(p.begin(), p.end(), [&](const next::Step& s) { return s.op == next::Op::Launch && name == s.name; });
}

void programs() {
    const Pack pack = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    const Spec& s = pack.spec;
    const Settings set = given();
    next::Cursor at{1 << 20}, ram{1ull << 40}, mapped{1ull << 41}, lent{1ull << 42};
    const Weights w = place_weights(pack, true, at, ram).at;
    const Work o = lay_work(s, set, at);
    const ExpertTables t = lay_tables(s, set, 100, 0, at);
    const Exchange x = lay_exchange(s, set, mapped);
    const Card c{s, w, o.state, o.records, t, x, set.rope, set.routes, 46, false};

    const ReadBuffers b = lay_read(s, set, 1024, 3000, true, lent);
    const ReadExchange io = lay_read_exchange(s, 1024, mapped);
    check(b.streams[0] != nullptr && b.streams[1] != nullptr && b.batch_pairs >= 1024, "two sets of streams, and an expert that every row asks for");
    std::vector<uint8_t> host(state_bytes(s)), later(state_bytes(s));
    const ChunkAt here{1000, 2048, 1024, 1, {{0, 1000}}}, kept{1000, 2048, 1024, 1, {{0, 600, host.data()}, {600, 398, later.data()}, {998, 2}}};
    for (int l = 0; l < (int) s.layers.size(); ++l) {
        const next::Program p = mixer_program(c, b, io, here, l, false), normed = mixer_program(c, b, io, here, l, true);
        const Order main = order(p, kMain);
        check(main.signals == std::vector<int>{kRouted} && main.waits.empty() && p.size() == normed.size() + 1, "a layer up to its routing tells the host once");
        check(launches_of(p, "gdn_recurrence") == (s.layers[(size_t) l].mixer == Mixer::DeltaNet) &&
                  launches_of(p, "qsa_prompt_attn_batch") == (s.layers[(size_t) l].mixer == Mixer::Attention), "a layer's own mixer");
        const bool delta = s.layers[(size_t) l].mixer == Mixer::DeltaNet;
        const next::Program cut = mixer_program(c, b, io, kept, l, false);
        const size_t saved = state_program(s, o.state, host.data(), true, l).size();
        check(cut.size() == p.size() + 2 * saved + (delta ? 4 : 2), "at a save only what carries the state from row to row stops");
        check(launches_of(cut, delta ? "gdn_recurrence" : "native_qsa_indexer_append_batch") == 3 && launches_of(cut, "row_product") == launches_of(p, "row_product"),
              "and the products take all rows at once");
        check(norms_next(c.w, l) == (l + 1 < (int) s.layers.size() && !s.layers[(size_t) l + 1].ngram), "the n-gram rows come before the next norm");
        check(update_program(c, b, here, l, false).size() == 2, "the experts' sum, and its way into the streams");
    }
    Settings split = set;
    split.kv_on_card = 4096;
    const ReadBuffers copied = lay_read(s, split, 1024, 3000, true, lent);
    const auto attends = (int) (std::ranges::find(s.layers, Mixer::Attention, &Layer::mixer) - s.layers.begin());
    check(cache_rows_program(c, b, attends, 0, 2048, true).empty() && cache_rows_program(c, copied, 0, 0, 2048, true).empty() &&
              cache_rows_program(c, copied, attends, 0, 0, true).empty(), "rows that are all on the card stay where they are");
    check(launches_of(cache_rows_program(c, copied, attends, 2046, 3000, false), "copy_from_mapped") == 4, "others are read from a whole copy: codes and scales");
    const float* const px = (const float*) (1ull << 44);
    const next::Program plain = embed_program(c, b, here, {}), seen = embed_program(c, b, here, {{100, 60, px, 10}});
    const auto row = std::find_if(seen.begin(), seen.end(), [](const next::Step& i) { return i.op == next::Op::Copy; });
    check(seen.size() == plain.size() + 1 && row != seen.end() && row->copy.to == b.update + 100 * s.width && row->copy.from == px &&
              row->copy.bytes == (size_t) 60 * s.width * 4 && row + 2 == seen.end(), "a picture's rows take the place of its tokens' before the streams part");
    const std::vector<ExpertRows> list{{3, 0, 700}, {9, 700, 300}, {17, 1000, 24}};
    const next::Program two = batch_program(c, b, 5, 1000, list, {1, 3, 700, 324}, {4096, 8192, 12288});
    check(order(two, kMain).launches == 1 + 2 * 4, "a batch gathers its rows, then each expert is widened and multiplied");
    check(order_program(s, b, io, 1000, 3).size() == 2, "its rows' order goes to the card first");
    Spec fp4 = s;
    for (bk::cpu::NativeFmt& f : fp4.expert_fmt) f.gu_type = f.up_type = f.d_type = GGML_TYPE_NVFP4, f.tail = 16;
    check(on_fp4_cores(fp4) && !on_fp4_cores(s), "NVFP4 experts run as they are");
    const ReadBuffers coded = lay_read(fp4, set, 1024, 3000, true, lent);
    check(coded.inputs == nullptr && coded.input_codes != nullptr && b.input_codes == nullptr, "and each way has its own buffers");
    const Card as_fp4{fp4, w, o.state, o.records, t, x, set.rope, set.routes, 46, false};
    check(order(batch_program(as_fp4, coded, 5, 1000, list, {1, 3, 700, 324}, {4096, 8192, 12288}), kMain).launches == 2 + 3, "a batch of these is one launch a product");
    check(order(order_program(fp4, coded, io, 1000, 3), kMain).copies == 2, "which read on the card where each expert is");

    float* const waits = (float*) (1ull << 43);
    const Order in = order(rows_in_program(s, b, here, waits), kRowsIn), on_main = order(rows_in_program(s, b, here, waits), kMain);
    check(in.waits == std::vector<int>{kRowsOut0 + 1} && in.signals == std::vector<int>{kRowsIn0 + 1} && on_main.waits == in.signals && in.copies == 1,
          "rows come in once the buffer's last ones are out");
    const Order out = order(rows_out_program(s, b, here, waits), kRowsOut), told = order(rows_out_program(s, b, here, waits), kMain);
    check(told.signals == std::vector<int>{kComputed0 + 1} && out.waits == told.signals && out.signals == std::vector<int>{kRowsOut0 + 1}, "and go out once computed");
    const next::Program draft = draft_rows_program(c, b, here, 100, 900);
    check(launches_of(draft, "kv_append") >= 1 && order(draft, kMain).launches == (int) draft.size(), "the drafter's rows end in its cache");
    check(launches_of(draft, "gr_write") + launches_of(draft, "gr_write_norm_rs") == 0, "and nothing is written back");

    std::vector<const void*> whole, parts;
    for (const next::Step& i : state_program(s, o.state, host.data(), true, kNgramPart)) parts.push_back(i.copy.to);
    for (const next::Step& i : state_program(s, o.state, host.data(), true)) whole.push_back(i.copy.to);
    for (int l = 0; l < (int) s.layers.size(); ++l)
        for (const next::Step& i : state_program(s, o.state, host.data(), true, l)) parts.push_back(i.copy.to);
    std::sort(whole.begin(), whole.end()), std::sort(parts.begin(), parts.end());
    check(whole == parts, "the layers' parts of the running state are the whole of it");

    const std::vector<int32_t> tokens{5, 6, 7};
    const ReadInputs i = read_inputs(s, tokens.data(), 3, 8, 5000);
    check(i.tokens == std::vector<int32_t>{5, 6, 7, 8} && i.step.size() == 12 && i.step[0] == 5000 && i.step[4] == 5001, "a group's tokens, the one after them, its steps");
}

void pictures() {
    const Patches p = patches_of(vision::Image{640, 320, std::vector<uint8_t>((size_t) 640 * 320 * 3, 128)});
    check(p.nx() == 20 && p.ny() == 10 && p.rows.size() == (size_t) p.tokens() * 4 * 768, "a picture is cut into patches of 16 pixels, four a token");
    check(most_tokens({}) == vision::Geometry{}.min_tokens && most_tokens({p, {{32, 32}, {}}}) == 200, "the tower's room is for the largest");
    vision::Video film;
    film.canvas = {64, 32}, film.indices = {0, 12, 24}, film.frames.assign((size_t) 3 * 64 * 32 * 3, 7);
    const std::vector<Patches> groups = patches_of(film);
    check(groups.size() == 2 && groups[1].tokens() == 2 && groups[1].rows.size() == (size_t) 2 * 4 * 1536, "a video is cut two frames at a time");

    const float* const px = (const float*) 4096;
    const std::vector<int32_t> at = places_of({{2, 6, px, 3}}, 12);   // two tokens, a picture of 3 by 2, text
    const auto is = [&](int64_t cell, int t, int h, int w) { return at[(size_t) cell * 3] == t && at[(size_t) cell * 3 + 1] == h && at[(size_t) cell * 3 + 2] == w; };
    check(at.size() == 36 && is(1, 1, 1, 1) && is(2, 2, 2, 2) && is(4, 2, 2, 4) && is(7, 2, 3, 4) && is(8, 5, 5, 5) && is(11, 8, 8, 8),
          "a picture's rows lie in height and width, and text goes on after its longer side");
    const std::vector<int32_t> plain = places_of({}, 3);
    check(plain == std::vector<int32_t>{0, 0, 0, 1, 1, 1, 2, 2, 2}, "without pictures a position is itself");

    Flags f;
    f.max_context = 131072;
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const auto places = [&] {
        next::Cursor c{4096};
        return lay_work(s, read_flags(f, s), c).state.places;
    };
    check(places() == nullptr, "no table without pictures");
    f.vision_external = true;
    check(places() != nullptr && !read_flags(f, s).tower && read_flags(f, s).refusal.empty(), "pictures encoded elsewhere need the table alone");
    f.prefill = "0";
    check(!read_flags(f, s).refusal.empty(), "windows take no pictures");
}

}  // namespace

int main() {
    chunks();
    sorting();
    sizes();
    programs();
    pictures();
    if (failures == 0) std::printf("ok\n");
    return failures == 0 ? 0 : 1;
}
