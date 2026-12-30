// tests/models/qwen4exp/next/calc_test.cpp - the Qwen4 family's calculations on a small pack: its metadata, where its
// weights and buffers go, and the programs of a window.
#include "models/qwen4exp/next/calc/ahead.hpp"
#include "models/qwen4exp/next/calc/draft.hpp"
#include "models/qwen4exp/next/calc/kv_rows.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/calc/ngrams.hpp"
#include "models/qwen4exp/next/calc/settings.hpp"
#include "models/qwen4exp/next/calc/spec.hpp"
#include "models/qwen4exp/next/calc/staging.hpp"
#include "models/qwen4exp/next/calc/state.hpp"
#include "models/qwen4exp/next/calc/steering.hpp"
#include "models/qwen4exp/next/calc/warm.hpp"
#include "models/qwen4exp/next/calc/weights.hpp"
#include "models/qwen4exp/next/calc/window.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/calc/memory.hpp"
#include "tiny.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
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
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

void packs() {
    const Pack p = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    check(p.error.empty(), "a whole pack is read: " + p.error);
    const Spec& s = p.spec;
    check(s.layers.size() == 48 && s.attn_layers == 12 && s.delta_layers == 36, "every fourth layer is attention");
    check(s.layers[3].mixer == Mixer::Attention && s.layers[3].state == 0 && s.layers[7].state == 1 && s.layers[4].state == 3 &&
              s.layers[1].ngram && !s.layers[2].ngram, "a layer's index among its kind");
    check(s.vocab == 9088 && s.hyper() == 10240 && s.conv_cols() == 10240 && s.value_cols() == 6144 && s.q_cols() == 6144, "the widths");
    check(s.draft_experts == 512 && s.draft_expert_type == 168 && s.draft_blob == 2476800 && s.max_blob == 2476800, "the experts' forms");
    const Tensor& q = p.tensors.at("blk.3.attn_q.weight");
    const auto lay = bk::exl3n::blob_layout(tiny::kX3, 2560, 12288);
    check(q.pieces.size() == 3 && q.pieces[1].to == lay.suh && q.pieces[2].to == lay.svh && q.pieces[2].bytes == 12288 * 2 &&
              q.pieces[1].offset == q.pieces[0].offset + q.pieces[0].bytes, "an EXL3 matrix is read in three pieces");
    auto keys = tiny::keys();
    keys["embedding_length"] = "512";
    check(has(tiny::read(keys, tiny::whole(), tiny::experts()).error, "none of the built shapes"), "other widths are refused");
    check(has(tiny::read(tiny::keys(), tiny::whole(), tiny::experts(47)).error, "experts.layout"), "a missing expert layer");
    tiny::Source bad = tiny::whole();
    bad.draft += "extra exl3_999 1 1 0 2\n";
    check(has(tiny::read(tiny::keys(), bad, tiny::experts()).error, "does not read"), "a drafter's tensor in an unknown form");
    tiny::Source plain = tiny::whole();
    plain.draft.clear();
    const Pack none = tiny::read(tiny::keys(), plain, tiny::experts());
    check(none.error.empty() && none.spec.draft_experts == 0, "a pack without a drafter");
}

void weights() {
    const Pack p = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    next::Cursor card, ram;
    const WeightPlan sized = place_weights(p, true, card, ram);
    check(sized.error.empty(), "every tensor has its place: " + sized.error);
    next::Cursor at{1 << 20}, in_ram{1ull << 40};
    const WeightPlan plan = place_weights(p, true, at, in_ram);
    check(at.at - (1 << 20) == card.at && in_ram.at - (1ull << 40) == ram.at, "a layout measures what it hands out");
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const Placed& t : plan.tensors)
        if (!t.in_ram) spans.emplace_back((uint64_t) t.to, (uint64_t) t.to + t.bytes);
    std::sort(spans.begin(), spans.end());
    bool apart = !spans.empty();
    for (size_t i = 1; i < spans.size(); ++i) apart &= spans[i].first >= spans[i - 1].second;
    check(apart && spans.back().second <= at.at, "tensors do not overlap");
    const Weights& w = plan.at;
    check(w.layers.size() == 48 && w.layers[3].attn.q.rows == 12288 && w.layers[3].delta.qkv.w == nullptr && w.layers[2].delta.a != nullptr, "a layer's weights are its kind's");
    check(w.layers[5].ffn_read.down.scales == (const uint16_t*) (w.layers[5].ffn_read.down.codes + 320 * 10240), "scales follow their codes");
    check(w.ngram.conv_f16 && w.ngram.key.type == kTypeF16 && w.head_read.inject.codes == nullptr && w.draft.experts != nullptr, "the parts of their own");

    const WidenPlan wide = plan_widening(p, plan.tensors);
    std::vector<uint8_t> values(wide.in_bytes);
    const core::LoadPlan reads = weight_reads(p, plan, wide, values.data(), 0, 0);
    uint64_t to_card = 0, on_card = 0;
    bool inside = true;
    for (const core::LoadItem& i : reads.items()) {
        if (i.dev != nullptr) to_card += i.bytes, inside &= (uint64_t) i.dev >= (1 << 20) && (uint64_t) i.dev + i.bytes <= at.at;
        else if (i.host >= values.data() && i.host < values.data() + values.size()) inside &= i.host + i.bytes <= values.data() + values.size();
        else inside &= i.bytes == 9088ull * 2560 * 2;
    }
    for (const Placed& t : plan.tensors)
        if (!t.in_ram && t.widen == Widen::None) on_card += t.bytes;
    check(inside, "a read lands in its tensor's place");
    check(to_card > on_card - (1 << 20) && to_card <= on_card + 512ull * 2476800, "the reads fill the tensors");

    tiny::Source bad = tiny::whole();
    bad.mixes.pop_back();
    next::Cursor c, r;
    check(has(place_weights(tiny::read(tiny::keys(), bad, tiny::experts()), true, c, r).error, "8-bit copy of mtp."), "a missing 8-bit copy is named");
    check(place_weights(tiny::read(tiny::keys(), bad, tiny::experts()), false, c, r).error.empty(), "without drafts the drafter is not asked for");
    Pack less = p;
    less.tensors.erase("blk.7.attn_k.weight");
    check(has(place_weights(less, false, c, r).error, "blk.7.attn_k.weight is missing"), "a missing tensor is named");
    less = p;
    less.tensors.at("blk.0.ssm_alpha.weight").type = kTypeBf16;
    check(has(place_weights(less, false, c, r).error, "not of the 16-bit format"), "a DeltaNet's gates are of one format");
}

void widening() {
    const uint16_t f16[2] = {0x3C00, 0xB800}, bf16[2] = {0x3F80, 0xBF00};   // 1, -0.5
    float out[2];
    widen(Widen::OnePlus, kTypeF16, f16, 2, out);
    check(out[0] == 2.f && out[1] == 0.5f, "a gain is stored less one");
    widen(Widen::NegExp, kTypeBf16, bf16, 2, out);
    check(out[0] == (float) -std::exp(1.0) && out[1] == (float) -std::exp(-0.5), "a decay is stored as a logarithm");
    widen(Widen::Same, kTypeBf16, bf16, 2, out);
    check(out[0] == 1.f && out[1] == -0.5f, "a plain vector keeps its values");
}

Settings given(int spec, int suffix, const char* kv = "int8") {
    Flags f;
    f.max_context = 131071, f.kv = kv, f.spec = spec, f.suffix_draft = suffix;
    return read_flags(f, tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec);
}

void settings() {
    check(given(0, 3).rows == 1 && given(0, 3).drafts == 0, "no speculation: windows of one row");
    check(given(2, 0).rows == 2 && given(2, 0).drafts == 1, "a window holds the last token and the drafts");
    check(given(-1, 3).rows == 8 && given(-1, 3).drafts == 7, "without a word about it the pack's drafter is used");
    {
        Spec bare = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
        bare.draft_experts = 0;
        Flags f;
        f.max_context = 131071, f.kv = "int8", f.spec = -1, f.suffix_draft = 3;
        check(read_flags(f, bare).rows == 1, "and nothing is drafted without one");
    }
    {
        Flags f;
        f.max_context = 131071, f.spec = 4, f.suffix_draft = 3, f.mtp_max_t = 2;
        const Settings own = read_flags(f, tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec);
        check(own.rows == 4 && own.drafts == 1, "the drafter's windows may be narrower than those of a repeat");
    }
    check(given(2, 3).rows == 4 && given(2, 3).drafts == 1 && given(8, 3).rows == 8, "a repeat in the text may add two rows, within the widest window");
    check(given(2, 3).refusal.empty() && has(given(2, 3, "fp8").refusal, "--kv fp8"), "the caches' formats");
}

/// Two layouts of the same buffers: what one measures, the other hands out.
void memory() {
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const Settings set = given(2, 3);
    next::Cursor c{1 << 20};
    const Work w = lay_work(s, set, c);
    check(c.at - (1 << 20) == next::measure([&](next::Cursor& m) { (void) lay_work(s, set, m); }), "a layout measures what it hands out");
    check(w.window.pos_i - w.window.pos == 4 * 26 && w.window.idx_blocks == 131072 / 4 + 2 && w.window.chosen_cells == 2051, "a window's shapes");
    check(w.state.cells == 131072 && w.state.kv.size() == 12 && w.records.rows == 4, "the conversation's");
    next::Cursor m;
    const Exchange x = lay_exchange(s, set, m);
    check((uint64_t) x.results > (uint64_t) x.ngram && m.at > 48ull * 4 * 2560 * 4, "the exchange has every layer's inputs");
    next::Cursor t, staged;
    check(lay_tables(s, set, 100, 0, t).ram == nullptr && lay_tables(s, set, 100, 2, staged).stride >= (int64_t) s.max_blob && staged.at > t.at,
          "the staged share's tables are there only with staging slots");
    const GrowingArrays g = cache_arrays(s, set);
    check(g.page.size() == 12 * 5 + 4 + 2 && g.past.size() == g.page.size() && g.page[0] == 4 * 512 && g.page[2] == 4 * 2 * 4 * 2 && g.past[4] == 1024,
          "a page of each growing array");
    check(!splits_kv(set) && std::ranges::count(g.on_card, set.context) == (int64_t) g.page.size(), "every position's on the card");
    Settings split = set;
    split.kv_on_card = 20480;
    const std::vector<int64_t> some = cache_arrays(s, split).on_card;
    check(splits_kv(split) && std::ranges::count(some, 20480) == 12 * 4 && some[4] == set.context && some[60] == set.context,
          "or an attention layer's rows of the first ones, the keys that choose them and the drafter's rows whole");
    std::vector<uint8_t*> at;
    for (size_t i = 0; i < g.page.size(); ++i) at.push_back(reinterpret_cast<uint8_t*>((i + 1) << 30));
    const State st = bind_caches(w.state, set, at);
    check(st.kv[1].k.at == at[5] && (uint8_t*) st.kv[1].v.scales == at[8] && st.draft_kv.k.at == at[60] && (uint8_t*) st.sin == at.back(), "the arrays go to their caches");
}

std::string steps(const next::Program& p, int stream) {
    std::string text;
    for (const next::Step& s : p) {
        if (s.stream != stream) continue;
        if (s.op == next::Op::Launch) text += std::string(s.name) + " ";
        else text += (s.op == next::Op::Wait ? "wait" : "signal") + std::to_string(s.event) + " ";
    }
    return text;
}
size_t count(const std::string& text, const std::string& part) {
    size_t n = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++n;
    return n;
}

/// Every wait follows its event's signal, and no event is signalled again before the streams that wait for it did.
bool ordered(const next::Program& p) {
    std::vector<int> signals(kEventCount);
    for (const next::Step& s : p) {
        if (s.op == next::Op::Signal) ++signals[s.event];
        if (s.op == next::Op::Wait && signals[s.event] == 0) return false;
    }
    return true;
}

void window() {
    const Pack pack = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    const Spec& s = pack.spec;
    const Settings set = given(2, 3);
    next::Cursor at{1 << 20}, ram{1ull << 40}, mapped{1ull << 41};
    const Weights w = place_weights(pack, true, at, ram).at;
    const Work o = lay_work(s, set, at);
    ExpertTables t = lay_tables(s, set, 100, 2, at);
    const Exchange x = lay_exchange(s, set, mapped);
    const Card c{s, w, o.state, o.records, t, x, set.rope, set.routes, 46, false};
    const next::Program staged = window_program(c, o.window, 2);
    check(ordered(staged), "every wait has its signal before it");
    const std::string main = steps(staged, kMain);
    check(count(main, "hc_fused_read ") == 97 && count(main, "dec_gdn_rec ") == 36 && count(main, "qsa_dec_attn ") == 12 &&
              count(main, "dec_moe_combine ") == 48, "every layer's halves, mixers and experts, and the head's read");
    check(count(main, "dec_moe_exl3_tail ") == 96 && count(steps(staged, kStage), "dec_moe_stage ") == 48, "the staged experts run after the card's own");
    check(count(steps(staged, kLazy), "gdn_commit_beside ") == 47, "late commits go on beside every layer but the last");
    check(count(main, "wait" + std::to_string(kLazyJoin) + " ") == 36, "and are waited for by the layers they change, and at the end");
    check(steps(staged, kNgram).starts_with("wait") && count(main, "native_ple_window ") == 1, "the n-gram rows join one layer");
    t.ram = nullptr;
    const next::Program plain = window_program(c, o.window, 2);
    check(count(steps(plain, kMain), "dec_moe_exl3_tail ") == 48 && steps(plain, kStage).empty(), "without RAM copies nothing is staged");
    bool inner = false;
    for (const next::Step& i : plain) inner |= i.stream == kMain && i.op == next::Op::Launch && i.start == next::Start::OverlapInner;
    check(inner && plain.size() < staged.size(), "the first read waits for the inputs and overlaps itself");

    const next::Program commit = commit_program(c);
    check(steps(commit, kCommit) == "copy_i32_from_mapped gdn_commit_begin native_qsa_indexer_commit_layers copy_indexed gdn_commit_layers_dyn ",
          "a commit's steps");
    check(steps(late_commit_program(c), kCommit) == "gdn_commit_lazy ", "the late layers' on their own");
    check(reset_program(c).size() == 2 + 3 * 12, "a reset clears what positions carry on");
}

/// The rows' way into the caches and out of them, for each of their formats.
void forms() {
    const Pack pack = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    const Spec& s = pack.spec;
    const auto program = [&](const char* kv, const auto& check_with) {
        const Settings set = given(2, 0, kv);
        next::Cursor at{1 << 20}, ram{1ull << 40}, mapped{1ull << 41};
        const Weights w = place_weights(pack, true, at, ram).at;
        const Work o = lay_work(s, set, at);
        const GrowingArrays g = cache_arrays(s, set);
        std::vector<uint8_t*> arrays;
        for (size_t i = 0; i < g.page.size(); ++i) arrays.push_back(reinterpret_cast<uint8_t*>((i + 1) << 30));
        const Card c{s, w, bind_caches(o.state, set, arrays), o.records, lay_tables(s, set, 100, 0, at), lay_exchange(s, set, mapped), set.rope, set.routes, 46, false};
        const next::Program p = window_program(c, o.window, 2);
        check(ordered(p), "every wait has its signal before it");
        check_with(g, steps(p, kMain), steps(p, kKeys));
    };
    program("fp16", [](const GrowingArrays& g, const std::string& main, const std::string&) {
        check(g.page.size() == 12 * 3 + 2 + 2 && g.page[0] == 4 * 2 * 512 && count(main, "fwht256_cuda ") == 0, "halves: no scales, nothing turned");
    });
    for (const char* kv : {"q4_0", "nvfp4"})
        program(kv, [](const GrowingArrays& g, const std::string& main, const std::string& keys) {
            check(g.page[0] == 4 * 2 * 144 && count(main, "fwht256_cuda native_qsa_gate_apply native_quantize_q8_1 ") == 12, "4 bits: what they gave turns back before its gate");
            check(count(keys, "qsa_dec_kv_post ") == 12 && count(keys, "fwht256_cuda ") == 0, "and the rows turn on their way in");
        });
    program("k8v4", [](const GrowingArrays& g, const std::string& main, const std::string& keys) {
        check(g.page.size() == 12 * 4 + 4 + 2 && g.page[0] == 4 * 2 * 256 && g.page[1] == 4 * 2 * 144 && g.page[2] == 4 * 2 * 8, "8-bit keys, 4-bit values");
        check(count(keys, "kv_append_q8_step kv_append_q4_step ") == 24 && count(main, "qsa_decode_attn_batch fwht256_cuda ") == 12, "each its own way");
    });
    check(!given(2, 0, "int4").refusal.empty() && kv_name(given(2, 0, "q4").kv) == "q4_0" && kv_name(given(2, 0, "").kv) == "fp16", "their names");
    check(draft_form(given(2, 0, "k8v4").kv) == given(2, 0, "int8").kv, "the drafter keeps 8-bit rows beside mixed ones");
}

void ropes() {
    using Type = bk::RopeScalingType;
    Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    Flags f;
    f.max_context = 131072;
    const auto rope = [&] { return read_flags(f, s).rope; };
    check(rope().type == Type::None && rope().freq_base == s.rope_base && rope().orig_ctx == (double) s.context, "a pack's own rotation");
    f.rope.scale = 4;
    check(rope().factor == 1, "without a type nothing scales");
    s.rope_scaling = "yarn", s.rope_factor = 2, s.rope_trained = 32768, f.rope.scale = 0;
    check(rope().type == Type::YaRN && rope().factor == 2 && rope().orig_ctx == 32768 && rope().ext_factor == 1, "scaled as the pack says");
    f.rope.type = "linear", f.rope.scale = 3, f.rope.trained = 1000, f.rope.freq_base = 5000;
    check(rope().type == Type::Linear && rope().factor == 3 && rope().orig_ctx == 1000 && rope().freq_base == 5000 && rope().ext_factor == 0, "a flag goes first");
    check(read_flags(f, s).refusal.empty(), "and runs");
    f.rope.scale = 0.5;
    check(!read_flags(f, s).refusal.empty(), "it extends, or not at all");
    f.rope = {}, s.rope_scaling = "longrope";
    check(!read_flags(f, s).refusal.empty(), "a type the kernels do not know");
    f.rope.type = "none";
    check(rope().type == Type::None && read_flags(f, s).refusal.empty(), "but for the flag that turns it off");
}

void steering() {
    const Pack pack = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    Spec s = pack.spec;
    s.width = 2;
    next::Options o;
    o.control_vectors = {"a"}, o.control_vectors_scaled = {"dir:b:0.5,c:2"}, o.control_vector_layers = {"2", "5"}, o.cvec_mode = "project";
    SteeringFlags f = steering_flags(o);
    check(f.error.empty() && f.files.size() == 3 && f.files[1] == std::pair<std::string, float>("dir:b", 0.5f) && f.first == 2 && f.last == 5 && f.project, "the flags");
    const VectorFile one{"one", "", {{0, {9, 9}}, {3, {3, 0}}, {4, {0, 0}}, {900, {1, 1}}}, 1}, two{"two", "", {{3, {0, 8}}, {7, {1, 1}}}, 0.5f};
    Steering v = steering_of({one, two}, f, s);
    check(v.error.empty() && v.strengths[3] == 5 && v.directions[6] == 0.6f && v.directions[7] == 0.8f && v.name == "project:2-5", "files scaled and summed, to length 1");
    check(v.strengths[0] == 0 && v.strengths[4] == 0 && v.strengths[7] == 0, "neither the first layer, one of no length, nor one out of the range");
    f.single = 3;
    v = steering_of({one, two}, f, s);
    check(v.strengths[2] == 5 && v.strengths[5] == 5 && v.directions[10] == 0.6f && v.name == "project:2-5:single3", "one layer's for all");
    f = steering_flags({});
    v = steering_of({one, two}, f, s);
    check(v.strengths[3] == 1 && v.directions[6] == 3 && v.directions[7] == 4 && v.strengths[7] == 1 && v.last == (int) s.layers.size() - 1, "added as they are");
    const VectorFile none{"none", "", {{0, {1, 1}}}, 1}, narrow{"narrow", "", {{1, {1}}}, 1};
    check(!steering_of({none}, f, s).error.empty() && !steering_of({narrow}, f, s).error.empty(), "no direction, or of another width");
    o.control_vectors_scaled = {"b"};
    check(!steering_flags(o).error.empty(), "a scale is missing");

    const Settings set = given(2, 0);
    next::Cursor at{1 << 20}, ram{1ull << 40}, mapped{1ull << 41};
    Weights w = place_weights(pack, true, at, ram).at;
    const Work work = lay_work(pack.spec, set, at);
    const ExpertTables t = lay_tables(pack.spec, set, 100, 0, at);
    const Exchange x = lay_exchange(pack.spec, set, mapped);
    w.layers[3].steered = w.layers.back().steered = true;
    const Card c{pack.spec, w, work.state, work.records, t, x, set.rope, set.routes, 46, false};
    const std::string main = steps(window_program(c, work.window, 2), kMain);
    check(count(main, "dec_moe_combine cvec_apply ") == 2 && count(main, "cvec_apply") == 2, "a steered layer's update goes in before the vector, not with the next read");
}

void drafts() {
    const Pack pack = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    const Spec& s = pack.spec;
    Flags f;
    f.max_context = 131072, f.kv = "int8", f.spec = 3, f.suffix_draft = 3, f.mtp_window = 32768;
    const Settings set = read_flags(f, s);
    next::Cursor at{1 << 20}, ram{1ull << 40}, mapped{1ull << 41};
    const Weights w = place_weights(pack, true, at, ram).at;
    const Work o = lay_work(s, set, at);
    const ExpertTables t = lay_tables(s, set, 100, 0, at);
    const Exchange x = lay_exchange(s, set, mapped);
    const Card c{s, w, o.state, o.records, t, x, set.rope, set.routes, 46, false};
    check(o.draft.s.chosen_cells == 32768 && o.draft.s.streams != o.window.streams && o.draft.s.logits != o.window.logits && o.draft.s.mixed == o.window.mixed,
          "the drafter works in the window's scratch but keeps its results");
    const next::Program caught = catch_up_program(c, o.draft, o.window.streams, 2), first = first_draft_program(c, o.draft, o.window.streams, 2, true),
                        only = first_draft_program(c, o.draft, o.window.streams, 2, false), second = next_draft_program(c, o.draft, 1, false);
    for (const next::Program* p : {&caught, &first, &only, &second}) check(ordered(*p), "every wait of a draft has its signal before it");
    check(count(steps(caught, kMain), "qsa_dec_attn ") == 0 && count(steps(caught, kDraftSide), "qsa_dec_kv_post ") == 1, "catching up stops at the cache");
    check(count(steps(first, kMain), "mtp_step_end ") == 1 && count(steps(first, kDraftSide), "qsa_dec_kv_post ") == 1, "the first draft takes the last row's keys from it");
    check(only.size() < first.size() && steps(second, kDraftWarm).empty(), "the next step's input is made ready only where one may follow");
    const std::vector<int32_t> io = draft_inputs(s, set, {7, 8}, 5000);
    const size_t rows = (size_t) set.rows;
    check((int64_t) io.size() == draft_inputs_size(s, set) && io[0] == 7 && io[1] == 8 && io[rows] == 1 && io[rows + 1] == 0, "the tokens after the rows, and which row drafts");
    const int32_t* const step = io.data() + rows + 2;
    check(step[4] == 5001 && step[4 + 3] == 5002 && step[8] == 0 && step[rows * 4] == 5001 && step[rows * 4 + 4] == 5002, "a draft goes on where the last row is");
}

void inputs() {
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const WindowInputs in = window_inputs(s, 4, {7, 8}, 5000, {5000, 5001});
    check(in.tokens.size() == 2 && in.step == std::vector<int32_t>({5000, 5001, 1250, 2051, 5001, 5002, 1250, 2051}), "each row's step");
    check(in.pos.size() == 4 * 30 && in.pos[23] == 5000 && in.pos[24] == 5001 && in.pos[48] == 0 && in.pos[4 * 24 + 2] == 5001 &&
              in.pos[4 * 26] == 5000 && in.pos[4 * 26 + 4] == 5001, "a position for each head, part after part");
    check(commit_words(2, 5000, 4, 9) == std::vector<int32_t>({2, 1, 5000, 5001, -1, -1, 9}), "a commit's words");
}

void ngrams() {
    const int32_t tokens[] = {11, 12, 13};
    check(past_after(kNoPast, tokens, 0) == kNoPast && past_after(kNoPast, tokens, 1) == Past{-1, 11} && past_after({9, 10}, tokens, 1) == Past{10, 11} &&
              past_after({9, 10}, tokens, 3) == Past{12, 13}, "the two tokens before a position");
    const bk::PleConsts c = bk::ple_artifact_consts();
    const std::vector<uint32_t> all = ngram_rows_of({11, 12, 13}, {9, 10}, c), last = ngram_rows_of({13}, {11, 12}, c);
    check(all.size() == 3 * 16 && std::equal(last.begin(), last.end(), all.begin() + 32), "a token's rows do not depend on how the text is cut");
    check(ngram_rows_of({13}, {10, 12}, c) != last, "but on the two tokens before it");
}

void state() {
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const Settings set = given(2, 3);
    next::Cursor at{1 << 20};
    const Work w = lay_work(s, set, at);
    std::vector<uint8_t> host(state_bytes(s));
    const next::Program save = state_program(s, w.state, host.data(), true), load = state_program(s, w.state, host.data(), false);
    check(save.size() == 36 + 1 + 3 * 12 && load.size() == save.size(), "every part of the state is copied");
    const uint8_t* end = host.data();
    bool mirrored = true;
    for (size_t i = 0; i < save.size(); ++i) {
        mirrored &= save[i].copy.to == end && load[i].copy.from == end && save[i].copy.from == load[i].copy.to && save[i].copy.bytes == load[i].copy.bytes;
        end += save[i].copy.bytes;
    }
    check(mirrored, "one after another, and back to where they were");
    check((const uint8_t*) past_in(s, host.data()) == end && end + sizeof(Past) == host.data() + host.size(), "the tokens before it are the last bytes");
}

void staging() {
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const int slots = staging_slots(s);
    const std::vector<int32_t> share = staged_shares(s);
    check(slots >= 1 && slots <= bk::kDmStageMax && slots * bk::dec_moe_stage_stride((int64_t) s.max_blob) <= 16 * (int64_t) s.max_blob, "the staging's slots");
    check(share.size() == s.layers.size() * (bk::kDmCap + 1), "a count for each number of misses of each layer");
    bool within = true;
    for (size_t i = 0; i < share.size(); ++i) within &= share[i] >= 0 && share[i] <= slots && share[i] <= (int) (i % (bk::kDmCap + 1));
    check(within, "no more than there are misses or slots");
}

void ahead() {
    const Spec s = tiny::read(tiny::keys(), tiny::whole(), tiny::experts()).spec;
    const int rows = 2, width = 64, experts = 24;
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> code(-7, 7), byte(-90, 90);
    // a router whose values are whole steps of its blocks' scales comes back as it was
    RouterGuess g = empty_guess(2, experts, width);
    std::vector<float> router((size_t) experts * width);
    std::vector<uint16_t> bits(router.size());
    for (size_t i = 0; i < router.size(); ++i) {
        router[i] = i % 32 == 0 ? 7.0f : (float) code(rng);
        bits[i] = (uint16_t) (std::bit_cast<uint32_t>(router[i]) >> 16);   // BF16
    }
    put_router(g, 1, bits.data(), false);
    std::vector<uint8_t> blocks((size_t) rows * width / 32 * 36);
    std::vector<float> want((size_t) rows * experts), got(want.size());
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < width / 32; ++b) {
            uint8_t* const at = blocks.data() + (r * (width / 32) + b) * 36;
            const uint16_t half = 0x3800;   // 0.5
            std::memcpy(at, &half, 2);
            for (int i = 0; i < 32; ++i) {
                const int v = byte(rng);
                at[4 + i] = (uint8_t) (int8_t) v;
                for (int e = 0; e < experts; ++e) want[(size_t) (r * experts + e)] += 0.5f * (float) v * router[(size_t) (e * width + b * 32 + i)];
            }
        }
    for (int e = 0; e < experts; e += 5) bk::cpu::nibble_rows(router_of(g, 1), blocks.data(), rows, e, std::min(e + 5, experts), got.data(), experts);
    check(got == want, "the guess's scores are the router's");
    // the likeliest expert by hand
    const std::vector<float> scores = {5, 4, 0, 1, /* row 1 */ 4, 0, 5, 1};
    const std::vector<int32_t> none(4, -1), first{0, -1, -1, -1}, all(4, 3);
    check(likeliest_off_card(scores.data(), 2, 4, 2, none.data()) == 0, "the most weight over the rows");
    check(likeliest_off_card(scores.data(), 2, 4, 2, first.data()) == 2, "that the card does not hold");
    check(likeliest_off_card(scores.data(), 2, 4, 2, all.data()) == -1, "or none");
    // the read-ahead's program: on its own stream alone, into its own rows and the state it only reads
    const Pack pack = tiny::read(tiny::keys(), tiny::whole(), tiny::experts());
    next::Cursor card, ram;
    const WeightPlan w = place_weights(pack, false, card, ram);
    const Settings set = given(2, 3);
    next::Cursor at{1 << 20}, m{1 << 20};
    const Work work = lay_work(s, set, at);
    const uint64_t own = at.at;
    const AheadScratch a = lay_ahead(s, set, at);
    const uint64_t end = at.at;
    const ExpertTables tables = lay_tables(s, set, 8, 0, at);
    const Exchange io = lay_exchange(s, set, m);
    std::vector<float> to((size_t) (set.rows * s.experts));
    const Card c{s, w.at, work.state, work.records, tables, io, set.rope, {}, 46, true};
    const next::Program p = ahead_program(c, work.window, a, 1, 2, to.data());
    bool alone = true, inside = true;
    for (const next::Step& step : p) {
        alone &= step.stream == kAhead && step.op != next::Op::Signal && step.op != next::Op::Wait;
        if (step.op == next::Op::Copy && step.copy.way == next::Way::CardToCard) inside &= (uint64_t) step.copy.to >= own && (uint64_t) step.copy.to < end;
    }
    check(alone && inside, "the guess runs on a stream of its own, into rows of its own");
    check(p.back().op == next::Op::Copy && p.back().copy.to == to.data() && p.back().copy.bytes == 2 * (size_t) s.experts * 4, "its scores go to RAM");
}

}  // namespace

int main() {
    packs();
    weights();
    widening();
    settings();
    memory();
    window();
    forms();
    ropes();
    steering();
    drafts();
    inputs();
    ngrams();
    state();
    staging();
    ahead();
    if (failures == 0) std::printf("ok\n");
    return failures == 0 ? 0 : 1;
}
