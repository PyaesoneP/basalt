// tests/models/mistral5/next/calc_test.cpp - Mistral 5's calculations on a small pack: its metadata, where its weights and
// buffers go, the memory a start plans, a prompt cut into chunks, and the order of the card's work.
#include "models/mistral5/next/calc/counts.hpp"
#include "models/mistral5/next/calc/vision.hpp"
#include "models/mistral5/next/calc/conversation.hpp"
#include "models/mistral5/next/calc/forward.hpp"
#include "models/mistral5/next/calc/memory.hpp"
#include "models/mistral5/next/calc/read.hpp"
#include "models/mistral5/next/calc/settings.hpp"
#include "next/calc/memory.hpp"
#include "tiny.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::mistral5;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok && ++failures <= 30) std::printf("FAIL %s\n", what.c_str());
}
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

void packs() {
    const Pack p = tiny::read(tiny::keys(), tiny::layout(3, tiny::blob()));
    check(p.error.empty(), "a whole pack is read: " + p.error);
    const Spec& s = p.spec;
    check(s.blocks.size() == 4 && s.gdp_layers == 2 && s.attn_layers == 1 && s.moe_layers == 2, "the pattern's layers");
    check(s.blocks[0].name == 0 && s.blocks[0].moe == 0 && s.blocks[1].name == 2 && s.blocks[1].moe == -1 && s.blocks[2].name == 3 &&
              s.blocks[2].moe == 1 && s.blocks[2].mixer == Mixer::Attention && s.blocks[3].mixer == Mixer::None,
          "a block's name is its place in the pattern");
    check(s.expert_layers() == 3 && s.blob_bytes == tiny::blob() && s.mtp_depth == 3, "the experts and the drafter");
    const auto refuses = [](const char* key, const char* value, const char* why) {
        auto kv = tiny::keys();
        if (value) kv[key] = value;
        else kv.erase(key);
        const Pack q = tiny::read(kv, tiny::layout(3, tiny::blob()));
        check(has(q.error, why), std::string(key) + " refused with '" + why + "', not '" + q.error + "'");
    };
    refuses("vocab_size", nullptr, "lacks mistral5.vocab_size");
    refuses("layer_pattern", "\"ME?\"", "sublayer 2 is '?'");
    refuses("layer_pattern", "\"EM\"", "sublayer 0 is 'E'");
    refuses("embedding_length", "500", "does not run");
    refuses("expert_used_count", "17", "does not run");
    refuses("residual.stream_count", "1", "does not run");
    check(has(tiny::read(tiny::keys(), tiny::layout(2, tiny::blob())).error, "no experts for layer 2"), "a missing expert layer");
    check(has(tiny::read(tiny::keys(), tiny::layout(3, 100)).error, "bad line"), "a blob of another size");
    check(has(tiny::read(tiny::keys(), tiny::layout(3, tiny::blob(), 30)).error, "bad line"), "experts in another format");
}

void weights() {
    const Pack p = tiny::whole();
    next::Cursor card{1 << 20}, ram{256};
    const WeightPlan plan = place_weights(p, true, card, ram);
    check(missing_weight(p, plan.tensors).empty(), "nothing missing: " + missing_weight(p, plan.tensors));
    uint64_t at = 1 << 20;
    std::set<std::string> names;
    for (const Placed& t : plan.tensors) {
        check(names.insert(t.name).second, t.name + " is placed once");
        if (t.in_ram) continue;
        check((uint64_t) t.to == at, t.name + " follows the one before");
        at += next::round_up(p.tensors.at(t.name).bytes, next::kAlign);
    }
    check(at == card.at, "the cursor ends past the last tensor");
    check(plan.tensors.front().in_ram && plan.at.embedding == (const uint16_t*) 256, "the embedding is in RAM");
    check(plan.at.blocks.size() == 4 && plan.at.blocks[0].moe.shared_up.rows == 256 && plan.at.blocks[1].moe.layer == -1 &&
              plan.at.draft.moe.layer == 2, "the blocks' experts");
    next::Cursor none, none2;
    const WeightPlan alone = place_weights(p, false, none, none2);
    check(alone.tensors.size() < plan.tensors.size() && !alone.at.draft.in.w, "no drafter, no tensors of it");

    const core::LoadPlan reads = weight_reads(p, plan.tensors, 3, 0, true);
    uint64_t bytes = 0, want = 0;
    for (const core::LoadItem& i : reads.items()) bytes += i.bytes;
    for (const Placed& t : plan.tensors) want += p.tensors.at(t.name).bytes;
    check(bytes == want && reads.files().size() == 1, "every tensor is read once");

    Pack q = p;
    q.tensors.erase("blk.2.gdp_conv");
    check(missing_weight(q, plan.tensors) == "blk.2.gdp_conv is missing", "a missing tensor is named");
    q = p;
    q.tensors["output"].type = 0;
    check(has(missing_weight(q, plan.tensors), "output is not type 30"), "a tensor in another format is named");
}

Settings settings() {
    Settings set;
    set.context = 200000, set.kv_on_card = 200000, set.drafts = 3, set.read_rows = 512, set.read_group = 4096;
    return set;
}

void flags() {
    const Spec s = tiny::whole().spec;
    Flags f;
    f.max_context = 200000, f.spec = 4, f.kv_resident = 1, f.prefill_layer_major = 65536, f.reserve_mib = 700;
    const Settings set = read_flags(f, s);
    check(set.refusal.empty() && set.drafts == 3 && set.kv == KvFmt::Fp8 && set.kv_on_card == 1 && set.read_rows == 512 &&
              set.reserve == 700 * next::kMiB, "the served flags");
    const auto refuses = [&](const char* what, auto&& change) {
        Flags g = f;
        change(g);
        check(!read_flags(g, s).refusal.empty(), std::string("refused: ") + what);
    };
    refuses("another K/V format", [](Flags& g) { g.kv = "q4"; });
    refuses("a context past the pack's", [](Flags& g) { g.max_context = 1 << 21; });
    refuses("a short context", [](Flags& g) { g.max_context = 512; });
    refuses("pictures without a tower", [](Flags& g) { g.vision = true; });
    refuses("another model's encoder", [](Flags& g) { g.vision_external = true; });
    f.spec = 1, f.prefill_chunk = 0, f.kv_resident = 0;
    const Settings plain = read_flags(f, s);
    check(plain.drafts == 0 && plain.read_rows == 0 && plain.kv_on_card == 200000, "no drafter, no prompt path, every row on the card");
    f.prefill_chunk = 300;
    check(read_flags(f, s).read_rows == 384, "a chunk is whole blocks of rows");
}

void conversations() {
    Conversation c;
    c.pos = 10, c.rows = 4;
    check(settle(c, 0).what == Settling::Reset, "position 0 starts over");
    check(settle(c, 12).what == Settling::Keep && settle(c, 12).kept == 2 && settle(c, 14).kept == 4, "the kept rows");
    check(settle(c, 10).what == Settling::Refused && settle(c, 15).what == Settling::Refused, "a window keeps a row at least");
    const Conversation d = settled(c, 12);
    check(d.pos == 12 && d.rows == 0 && settle(d, 12).what == Settling::Nothing && settle(d, 11).what == Settling::Refused, "settled");
    c.known = false;
    check(settle(c, 12).what == Settling::Refused && settle(c, 0).what == Settling::Reset, "a failed call: only from the start");
}

void memory() {
    const Pack p = tiny::whole();
    const Spec& s = p.spec;
    next::Cursor card, ram;
    const Weights w = place_weights(p, true, card, ram).at;
    Settings set = settings();
    const uint64_t work = next::measure([&](next::Cursor& c) { (void) lay_work(s, w, set, c); });
    next::Cursor c{1ull << 32};
    const Work o = lay_work(s, w, set, c);
    check(c.at - (1ull << 32) == work, "a layout takes what it measures");
    check(o.window.pos == o.window.tokens + kRows + 1 && o.state.caches.size() == 1 && o.draft.s.rows == 1, "a window's inputs");
    set.kv_on_card = 1000;
    check(next::measure([&](next::Cursor& k) { (void) lay_work(s, w, set, k); }) < work && splits_kv(set), "rows kept in RAM take no VRAM");
    set = settings();

    const uint64_t huge = 1ull << 40;
    const MemoryPlan m = plan_memory(s, w, set, true, huge);
    check(m.refusal.empty() && m.work_bytes == work && m.read == ReadPlace::Own && m.staging_slots == 0, "all of it fits");
    check(has(plan_memory(s, w, set, true, work).refusal, "--max-context 200000"), "a context that does not fit is refused");
    const uint64_t tight = work + index_row_bytes(s, set) * 200000 + 128 * next::kMiB + (uint64_t) s.experts * slot_stride(s);
    check(plan_memory(s, w, set, true, tight).read == ReadPlace::None, "a head too small for the read's buffers: none");
    Weights big = w;
    big.head.rows = 1 << 24;
    check(plan_memory(s, big, set, true, tight).read == ReadPlace::InHead, "the head's memory holds the read's buffers");
    set.read_rows = 0;
    check(plan_memory(s, w, set, true, huge).read == ReadPlace::None, "no prompt path asked for");
    set = settings(), set.ram_budget = 1ull << 30;
    check(plan_memory(s, w, set, true, huge).staging_slots > 0 && plan_memory(s, w, set, false, huge).staging_slots == 0,
          "experts are staged from the copy the profile fills");

    const uint64_t g = 2 * next::kMiB, stride = (uint64_t) slot_stride(s);
    for (uint64_t room : {0ull, 1ull, 2ull << 20, 5ull << 20, 9ull << 20}) {
        const int64_t n = slots_in(s, room, g);
        check(n == 0 || (uint64_t) n * stride + kReadPast <= room / g * g, "the slots and the bytes read past them fit");
        check((uint64_t) (n + 1) * stride + kReadPast > room / g * g, "one slot more does not");
        const TierPlan t = plan_tier(s, set, room, 3ull << 20, g);
        check(t.least <= t.slots && t.slots <= 3 * s.experts, "a tier's bounds");
    }
    set.expert_slots = 7;
    check(plan_tier(s, set, huge, 0, g).slots == 7 && plan_tier(s, set, huge, 0, g).least == 7, "--expert-cache bounds the tier");
}

void positions() {
    for (int64_t context : {1000ll, 65536ll, 200000ll})
        for (int64_t pos = 0; pos < context; pos += 97) {
            const int64_t cells = cells_for(pos, context), room = room_from(pos, context);
            check(cells <= context && (cells == context || cells >= pos + 1024), "the backing is ahead of the position");
            check(room >= 1 && (room == INT_MAX || (cells_for(pos + room - 1, context) == cells && cells_for(pos + room, context) > cells)),
                  "room_from ends where the backing grows");
            check(keys_bound(pos, context) > pos && keys_bound(pos, context) <= context, "keys_bound covers the row's own");
        }
}

void reads() {
    std::mt19937 rng(3);
    for (int round = 0; round < 400; ++round) {
        const int64_t pos = rng() % 5000, n = 1 + rng() % 9000;
        const int rows = 1 << (4 + rng() % 6), chunks = 1 + (int) (rng() % 9);
        std::set<int64_t> cuts;
        for (int i = 0, k = (int) (rng() % 5); i < k; ++i) cuts.insert(pos + 1 + rng() % n);
        const std::vector<int64_t> stops(cuts.begin(), cuts.end());
        int64_t at = pos;
        size_t met = 0;
        const std::vector<ReadGroup> groups = plan_read(pos, n, stops, rows, chunks);
        for (const ReadGroup& g : groups) {
            check(g.pos == at && !g.chunks.empty() && (int) g.chunks.size() <= chunks, "a group follows the one before");
            for (const Chunk& c : g.chunks) {
                check(g.pos + c.row == at && c.rows >= 1 && c.rows <= rows, "a chunk follows the one before");
                at += c.rows;
                if (c.stop >= 0) check(c.stop == (int) met && stops[met++] == at, "a chunk ends at its stop");
                else check(!cuts.count(at), "no stop is missed");
            }
            check(g.pos + g.rows == at, "a group's rows");
        }
        check(at == pos + n && met == stops.size(), "the whole prompt, every stop");
    }
    const std::vector<int32_t> tokens{10, 11, 12, 13, 14};
    const ReadGroup g = plan_read(7, 5, {}, 4, 8).front();
    check(group_inputs(tokens.data(), g, 4) == std::vector<int32_t>{10, 11, 12, 13, 6, 7, 8, 9, 10, 14, 0, 0, 0, 10, 11, 0, 0, 0},
          "a chunk's tokens, the position before it, its positions");
    const float* px = (const float*) 4096;
    const std::vector<Overlay> parts = overlays_in({{10, 6, px}, {30, 4, px}}, 12, 20, 2);
    check(parts.size() == 2 && parts[0].pos == 0 && parts[0].rows == 4 && parts[0].from == px + 4 && parts[1].pos == 18 && parts[1].rows == 2,
          "a picture's rows inside a call");
}

std::string kernels(const next::Program& p, int stream = -1) {
    std::string names;
    for (const next::Step& s : p)
        if (stream < 0 || s.stream == stream) {
            if (s.op == next::Op::Launch) names += std::string(s.name) + " ";
            if (s.op == next::Op::Wait) names += "wait" + std::to_string(s.event) + " ";
            if (s.op == next::Op::Signal) names += "signal" + std::to_string(s.event) + " ";
        }
    return names;
}

void programs() {
    const Pack p = tiny::whole();
    const Spec& s = p.spec;
    next::Cursor card, ram, mem{1 << 20};
    const Weights w = place_weights(p, true, card, ram).at;
    const Settings set = settings();
    const Work o = lay_work(s, w, set, mem);
    const ExpertTables t = lay_tables(s, 8, mem);
    Weights one = w;
    one.blocks = {w.blocks[0]};   // a DeltaProduct with experts
    Card c{s, one, o.state, t, {false, true, false}};
    const std::string experts_in = "read_norm round_bf16 router_bf16 bf16_gemv_fp32_mmvf_multi moe_ring ";
    const std::string mixer = "read_norm round_bf16 bf16_gemv_fp32_mmvf_multi bf16_gemv_fp32_mmvf_multi gdp_conv gdp_prep gdp_scan "
                              "gdp_gate_norm round_bf16 bf16_gemv_fp32_mmvf_multi write_streams ";
    const std::string shared = "read_norm quantize_tokens run relu2_dense quantize_tokens run ";
    const std::string end = "latent_combine round_bf16 bf16_gemv_fp32_mmvf_multi add write_streams ";
    const std::string head = "read_norm round_bf16 bf16_gemv_fp32_mmvf_multi ";
    check(kernels(window_program(c, o.window, 2, 1, 1024)) == "embed_streams " + experts_in + mixer + shared + "moe_merge " + end + head,
          "the experts start before the mixer and are joined after the shared one: " + kernels(window_program(c, o.window, 2, 1, 1024)));
    c.use = {true, false, false};
    check(!has(kernels(window_program(c, o.window, 2, 1, 1024)), "moe_ring") && has(kernels(window_program(c, o.window, 2, 1, 1024)), "mask_off_card"),
          "every expert in VRAM: the CPU is not called");
    c.use = {true, true, true};
    const next::Program staged = window_program(c, o.window, 3, 3, 1024);
    check(kernels(staged, kStage) == "wait0 moe_stage_copy signal1 ", "the staged copy waits for the routing");
    check(has(kernels(staged, kMain), "signal0 moe_stage_plan moe_ring ") && has(kernels(staged, kMain), "wait1 mask_staged "),
          "the staged experts are computed once their copy is in");
    check(kernels(window_program(c, o.window, 1, 1, 1024), kStage) == "signal1 ", "one row stages nothing");

    check(!has(kernels(settle_program(c, o.window, {}, 4, 4, true)), "gdp_scan"), "all rows kept: the states are copied");
    check(kernels(settle_program(c, o.window, {}, 4, 2, true)) == "gdp_scan gdp_scan gdp_conv_commit ", "some kept: scanned again");
    const std::string keys = "embed_rows mtp_concat ";
    const auto count = [&](const std::string& text) {
        int n = 0;
        for (size_t at = 0; (at = text.find(keys, at)) != std::string::npos; ++at) ++n;
        return n;
    };
    check(count(kernels(settle_program(c, o.window, o.draft.s, 4, 3, true))) == 2 && count(kernels(settle_program(c, o.window, o.draft.s, 4, 1, true))) == 1 &&
              count(kernels(settle_program(c, o.window, o.draft.s, 4, 1, false))) == 0, "the drafter's rows whose next token is known");

    next::Cursor r;
    ReadBuffers b = lay_read(s, w, set, r);
    b.s.blas = (void*) 1;
    const Card all{s, w, o.state, t, {false, true, false}};
    const ReadPlan plan{b, o.draft.s, set, nullptr, {(uint8_t*) 256}};
    const ReadGroup g = plan_read(0, 1030, {512}, 512, 8).front();
    check(has(kernels(first_inputs_program(all, plan, g, {})), "router_select"), "the first block's routing comes first");
    for (size_t at = 0; at < w.blocks.size(); ++at) {
        const next::Program pass = pass_program(all, plan, g, at, {});
        std::multiset<int> signaled;
        for (const next::Step& step : pass)
            if (step.op == next::Op::Signal) signaled.insert(step.event);
        check(signaled.count(kRowsOut0) == 2 && signaled.count(kRowsOut1) == 1, "every chunk's rows go back to RAM");
        check(has(kernels(pass), "clip_bounds") == (w.blocks[at].moe.layer >= 0), "a run's experts in a block that has them");
        check((signaled.count(kPassDone) == 1) == (w.blocks[at].moe.layer >= 0), "a pass with experts marks its end");
    }
    check(next_expert_layer(w, 0) == 0 && next_expert_layer(w, 1) == 1 && next_expert_layer(w, 3) == -1, "the layer a pass reads next");

    std::vector<int32_t> log((size_t) s.expert_layers() * kMoePairs, 7);
    log[1] = -1, log[(size_t) 2 * kMoePairs] = 63;
    const std::vector<int32_t> routed = routed_experts(s, 3, log.data(), 2, 1);
    check(routed.size() == 7 + 8 + 4 && routed[0] == 7 && routed[7] == 64 + 7 && routed[15] == 2 * 64 + 63, "the experts a window chose");

    std::vector<int32_t> bounds, blocks;
    dense_bounds(300, bounds, blocks);
    check(bounds.size() == 602 && bounds[2 * 129 + 1] == 129 && blocks[2 * 128 + 1] == 1 && blocks[2 * 129 + 1] == 2, "a dense product's bounds");
}

void inputs() {
    const int32_t tokens[] = {11, 12, 13};
    std::vector<int32_t> io((size_t) io_stride(4), -7);
    call_inputs(tokens, 3, 100, 4, io.data());
    check((io == std::vector<int32_t>{11, 12, 13, -7, 99, 100, 101, 102, -7}), "a call's tokens, then the positions from the one before it");
    const std::vector<int32_t> chain = draft_inputs(5, 40);
    check((int) chain.size() == kMaxDrafts + 1 && chain[0] == 39 && chain[1] == 40 && chain.back() == 5, "a chain's positions and anchor");

    std::set<uint64_t> keys;
    int made = 0;
    for (const bool off : {false, true}) {
        for (int step = 0; step < kMaxDrafts; ++step, ++made) keys.insert(draft_key(step, off));
        for (const int64_t at : {1024, 1 << 20})
            for (int rows = 1; rows <= kRows; ++rows)
                for (int heads = 0; heads <= rows; ++heads, ++made) keys.insert(window_key(rows, heads, at, off));
    }
    check((int) keys.size() == made, "every program that differs has its own key");
}

void states() {
    const Pack p = tiny::whole();
    const Spec& s = p.spec;
    next::Cursor card, ram, mem{1 << 20};
    const Weights w = place_weights(p, true, card, ram).at;
    const Work o = lay_work(s, w, settings(), mem);
    const ExpertTables t = lay_tables(s, 8, mem);
    const Card c{s, w, o.state, t, {}};
    std::vector<uint8_t> to(running_layout(s, true).bytes());
    for (const bool drafts : {false, true}) {
        const next::Program out = state_program(c, to.data(), drafts, true), in = state_program(c, to.data(), drafts, false);
        size_t bytes = 0;
        bool back = out.size() == in.size();
        for (size_t i = 0; back && i < out.size(); ++i) {
            const next::Copy &a = out[i].copy, &b = in[i].copy;
            back = a.to == to.data() + bytes && b.from == a.to && b.to == a.from && b.bytes == a.bytes;
            bytes += a.bytes;
        }
        check(back && bytes == running_layout(s, drafts).bytes(), "a state goes back where it came from, all of it");
    }
}

void pictures() {
    Spec s = tiny::whole().spec;
    s.vision = {2, 256, 512, 2, 14, 1540, 2, 10000.f, 10, 12, 13};
    const auto grid = [&](int w, int h) { return patch_grid(s.vision, w, h); };
    check(grid(28, 29).x == 2 && grid(28, 29).y == 4, "a side takes whole merged tokens");
    check(grid(3080, 770).x == 110 && grid(3080, 770).y == 28, "a large picture is scaled into the model's size first");

    const PatchGrid g{4, 2};
    next::Cursor from{1 << 20};
    const TowerWork w = lay_tower(s, g, from);
    const uint64_t bytes = next::measure([&](next::Cursor& c) { (void) lay_tower(s, g, c); });
    check(from.at - (1 << 20) == bytes && w.layer[1].attn_norm > w.layer[0].attn_norm && (void*) w.scores == (void*) w.planar,
          "the last three groups of buffers share their memory");
    check(tower_tensors(s).size() == 2 * 6 + 6 && tower_tensors(s)[6].name == "v.blk.1.attn_norm", "the tower's tensors by name");
    const auto writes = [](const next::Program& p) { return p.size(); };
    check(writes(first_program(s, w, g, nullptr)) == 5 && writes(last_program(s, w, g, nullptr)) == 7, "the ends' steps");
    check(writes(layer_program(s, w, g, 0, nullptr)) == 1 + 2 + 3 + 1 + 1 + 3, "a small picture's layer takes one chunk of each");

    const next::Picture p = with_breaks({1, 2, 3, 4, 5, 6, 7, 8}, {4, 4}, {-1, -1}, {-2, -2});
    check(p.nx == 3 && p.ny == 2 && (p.rows == std::vector<float>{1, 2, 3, 4, -1, -1, 5, 6, 7, 8, -2, -2}), "a break after each line, the end after the last");
    vision::Image im{2, 1, {0, 100, 200, 0, 100, 200}};
    over_white(im, {255, 0});
    check((im.rgb == std::vector<uint8_t>{0, 100, 200, 255, 255, 255}), "a picture over white");
    const std::vector<float> planes = planes_of({2, 1, {0, 0, 0, 255, 255, 255}});
    check(planes[0] < 0 && planes[1] > 0 && planes[0] != planes[2], "a plane after the other, each normalized its own way");
}

void counts() {
    const ExpertCounts was{10, 0, 100, 5, 1, 50, 4, 1, 10, 20, 0, 0, 0}, now{40, 10, 250, 15, 3, 110, 24, 3, 60, 40, 0, 0, 0};
    check(work_text(now, was, 7, 2) ==
              "expert pairs: 30 on the card, 10 staged, 150 on the CPU (21.1% on the card); the CPU waited 2 ms on blobs and computed 60 ms, "
              "in 2 layers that read 20 pages from the drive (10000 us, 400 us a pair) and 8 that read none (5000 us, 400 us a pair); "
              "drafter steps 7 (2 saved)", "the log's line on the experts' work");
    check(!work_text({}, {}, 0, 0).empty(), "nothing done divides by nothing");
}

}  // namespace

int main() {
    packs();
    weights();
    flags();
    conversations();
    memory();
    positions();
    reads();
    programs();
    inputs();
    states();
    pictures();
    counts();
    std::printf(failures ? "%d failures\n" : "mistral5_calc_test: ok\n", failures);
    return failures ? 1 : 0;
}
