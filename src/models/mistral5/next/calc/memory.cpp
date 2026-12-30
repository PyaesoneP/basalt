// src/models/mistral5/next/calc/memory.cpp - see memory.hpp.
#include "models/mistral5/next/calc/memory.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>
#include <climits>

namespace basalt::mistral5 {
namespace {

namespace bk = basalt::kernels;
namespace mxp = basalt::prefill::mxfp8;
using next::Cursor;
using next::kMiB;
using next::take;

constexpr int64_t kStep = 65536, kAhead = 1024;       // the caches' backing grows by kStep, kAhead past the end at least
constexpr int64_t kChunkScores = 32ll << 20;          // floats of attention scores a prompt chunk holds at once
constexpr uint64_t kGraphs = 128 * kMiB;              // the recorded windows
constexpr uint64_t kBlas = 256 * kMiB;                // beside a prompt path of its own

/// The widest row an MXFP8 product or the activation between two reads or writes.
int64_t widest(const Spec& s, const Weights& w) {
    int64_t n = std::max<int64_t>({s.ff, s.expert_ff, s.q_cols(), 2 * (int64_t) s.width, w.draft.moe.shared_up.rows});
    for (const BlockWeights& b : w.blocks) n = std::max(n, b.moe.shared_up.rows);
    return n;
}

Scratch::Sorted lay_sorted(const Spec& s, int64_t pairs, int64_t held, Cursor& c) {
    Scratch::Sorted o;
    o.mine = take<int32_t>(c, pairs), o.row = take<int32_t>(c, pairs), o.to = take<int32_t>(c, pairs);
    o.expert = take<int32_t>(c, pairs);
    o.bounds = take<int32_t>(c, s.experts + 1), o.blocks = take<int32_t>(c, s.experts + 1);
    o.scratch = take<uint8_t>(c, (int64_t) bk::moe_sort_scratch((int) pairs, s.experts));
    o.mid = take<uint8_t>(c, (int64_t) mxp::act_bytes(held, s.expert_ff));
    o.hidden = take<float>(c, held * s.expert_ff);
    return o;
}

/// A forward's scratch for `rows` rows, its routed experts' for the first `moe_rows` of them.
Scratch lay_scratch(const Spec& s, int64_t wide, int rows, int moe_rows, int64_t keys, int64_t score_cap, Cursor& c) {
    const int64_t R = rows, E = s.width, P = (int64_t) moe_rows * s.used;
    Scratch o;
    o.rows = rows;
    o.tokens = take<int32_t>(c, io_stride(R)), o.pos = o.tokens + R + 1;
    o.streams = take<float>(c, R * kStreams * E);
    for (float** p : {&o.mix_in, &o.moe_in, &o.ff_in, &o.update, &o.routed, &o.final, &o.rounded, &o.idx_in}) *p = take<float>(c, R * E);
    o.proj = take<float>(c, R * std::max<int64_t>(s.gdp.conv_cols() + s.gdp.out_cols(), s.q_cols() + 2 * s.head_dim));
    o.conv = take<float>(c, R * s.gdp.conv_cols()), o.betas = take<float>(c, R * s.gdp_betas());
    o.gdp_out = take<float>(c, R * s.gdp.out_cols()), o.gdp_norm = take<float>(c, R * s.gdp.out_cols());
    o.idx_q = take<float>(c, R * s.idx_heads * s.idx_dim), o.idx_qf = take<float>(c, R * s.idx_heads * s.idx_dim);
    o.idx_kw = take<float>(c, R * (int64_t) next::round_up((uint64_t) (s.idx_dim + s.idx_heads), 16));
    o.idx_qw = take<float>(c, R * kIdxMaxHeads);
    o.attended = take<float>(c, R * s.q_cols());
    o.hidden = take<float>(c, R * wide);
    o.planes = take<uint8_t>(c, (int64_t) mxp::act_bytes(R, wide));
    o.score_cap = score_cap;
    o.scores = take<float>(c, score_cap);
    o.chosen = take<int32_t>(c, R * s.top_k);
    o.attn = take<uint8_t>(c, (int64_t) attn_scratch_bytes(rows, s.heads, s.top_k, keys));
    o.route = take<float>(c, R * s.experts), o.latent = take<float>(c, R * s.latent), o.latent_sum = take<float>(c, R * s.latent);
    o.ids = take<int32_t>(c, P), o.share = take<float>(c, P), o.pairs = take<float>(c, P * s.latent);
    o.sorted = lay_sorted(s, P, P, c);
    o.sorted.in = take<uint8_t>(c, (int64_t) mxp::act_bytes(moe_rows, s.latent));
    return o;
}

State lay_state(const Spec& s, const Settings& set, Cursor& c) {
    const int64_t E = s.width, G = s.gdp_layers, W = G * kRows;
    State o;
    const auto cache = [&](KvFmt fmt) {
        SdsaCache k;
        k.fmt = fmt;
        k.kv = take<uint8_t>(c, set.kv_on_card * (int64_t) kv_row_bytes(fmt));
        if (splits_kv(set)) k.card_rows = set.kv_on_card;
        return k;
    };
    for (int i = 0; i < s.attn_layers; ++i) o.caches.push_back(cache(set.kv));
    if (set.drafts > 0) o.draft_cache = cache(KvFmt::Bf16);
    o.gdp = take<float>(c, G * s.gdp_state()), o.gdp_after = take<float>(c, G * s.gdp_state());
    o.tail = take<float>(c, G * s.gdp_tail());
    o.last = take<float>(c, E);
    o.rec_in = take<float>(c, W * s.gdp.conv_cols()), o.rec_conv = take<float>(c, W * s.gdp.conv_cols());
    o.rec_betas = take<float>(c, W * s.gdp_betas());
    o.finals = take<float>(c, kRows * E);
    o.logits = take<float>(c, (int64_t) kRows * s.vocab);
    const int most = std::max(kRows, set.read_rows);
    o.bounds = take<int32_t>(c, 2 * (most + 1)), o.blocks = take<int32_t>(c, 2 * (most + 1));
    o.picks = take<int32_t>(c, kSharedTokens);
    o.logprobs = take<float>(c, kRows * bk::kLogprobStride);
    o.logprob_scratch = take<float>(c, (int64_t) bk::row_logprobs_scratch_floats(kRows, s.vocab));
    o.bias = take<float>(c, s.vocab), o.redraw_bias = take<float>(c, s.vocab);
    return o;
}

DraftState lay_draft(const Spec& s, int64_t wide, const Settings& set, Cursor& c) {
    const int64_t E = s.width;
    DraftState d;
    d.s = lay_scratch(s, wide, 1, 1, set.context, set.context, c);
    d.state = take<float>(c, E), d.joined = take<float>(c, 2 * E), d.in = take<float>(c, E), d.mixed = take<float>(c, E);
    d.logits = take<float>(c, s.vocab);
    d.logprobs = take<float>(c, kMaxDrafts * bk::kLogprobStride);
    d.logprob_scratch = take<float>(c, (int64_t) bk::row_logprobs_scratch_floats(1, s.vocab));
    d.pos = take<int32_t>(c, 2 * kMaxDrafts + 1), d.tokens = d.pos + kMaxDrafts;
    return d;
}

}  // namespace

Work lay_work(const Spec& s, const Weights& w, const Settings& set, Cursor& c) {
    const int64_t wide = widest(s, w);
    Work o;
    o.window = lay_scratch(s, wide, kRows, kRows, set.context, kRows * set.context, c);
    o.state = lay_state(s, set, c);
    if (set.drafts > 0) o.draft = lay_draft(s, wide, set, c);
    return o;
}

ReadBuffers lay_read(const Spec& s, const Weights& w, const Settings& set, Cursor& c) {
    const int64_t R = set.read_rows;
    ReadBuffers o;
    o.rows = set.read_rows;
    o.chunks = (int) std::max<int64_t>(1, set.read_group / R);
    o.run_chunks = std::clamp(kRunRows / o.rows, 1, o.chunks);
    const int64_t group = o.chunks * R, run = o.run_chunks * R, runs = (o.chunks + o.run_chunks - 1) / o.run_chunks;
    // (a chunk of a window's rows or fewer runs its experts as a window does; the runs take the others')
    o.s = lay_scratch(s, widest(s, w), o.rows, kRows, set.context,
                      std::min(R * set.context, std::max(kChunkScores, set.context)), c);
    o.streams[0] = o.s.streams, o.streams[1] = take<float>(c, R * kStreams * s.width);
    o.s.packed = take<uint16_t>(c, R * std::max({s.width, s.latent, s.gdp.out_cols()}));
    o.io = take<int32_t>(c, o.chunks * io_stride(R));
    if (splits_kv(set)) o.kv = take<uint8_t>(c, set.context * (int64_t) kv_row_bytes(set.kv));
    o.slots = take<unsigned long long>(c, s.experts);
    o.latent_stride = (int64_t) next::round_up(mxp::act_bytes(run, s.latent), next::kAlign);
    for (ReadBuffers::Stash& t : o.stash) {
        t.ids = take<int32_t>(c, group * s.used), t.share = take<float>(c, group * s.used);
        t.latent = take<uint8_t>(c, runs * o.latent_stride);
    }
    o.run = lay_sorted(s, run * s.used, kPiece, c);
    o.piece_bounds = take<int32_t>(c, s.experts + 1), o.piece_blocks = take<int32_t>(c, s.experts + 1);
    o.pairs = take<float>(c, run * s.used * s.latent);
    return o;
}

ExpertTables lay_tables(const Spec& s, int staging_slots, Cursor& c) {
    const int64_t all = (int64_t) s.expert_layers() * s.experts;
    ExpertTables t;
    t.card = take<unsigned long long>(c, all);
    t.log = take<int32_t>(c, (int64_t) s.expert_layers() * kMoePairs);
    t.ticket = take<uint32_t>(c, 1);
    t.stride = moe_stage_stride((int64_t) s.blob_bytes);
    if (staging_slots == 0) return t;
    t.ram = take<unsigned long long>(c, all), t.live = take<unsigned long long>(c, all);
    t.share = take<int32_t>(c, kMoePairs + 1), t.no_share = take<int32_t>(c, kMoePairs + 1);
    t.kind = take<int32_t>(c, kMoePairs);
    t.staging = take<uint8_t>(c, staging_slots * t.stride);
    return t;
}

void lay_exchange(const Spec& s, ExpertTables& t, Cursor& mapped) {
    t.bell = take<MoeBell>(mapped, 1);
    t.rows_out = take<float>(mapped, (int64_t) kRows * s.latent);
    t.ids_out = take<int32_t>(mapped, kMoePairs);
    t.pairs_in = take<float>(mapped, (int64_t) kMoePairs * s.latent);
}

int staging_slots(const Spec& s) {
    const auto blob = (int64_t) s.blob_bytes;
    return (int) std::min<int64_t>(kMoeStageMax, 16 * blob / moe_stage_stride(blob));
}

MemoryPlan plan_memory(const Spec& s, const Weights& w, const Settings& set, bool have_profile, uint64_t free) {
    MemoryPlan m;
    m.work_bytes = next::measure([&](Cursor& c) { (void) lay_work(s, w, set, c); });
    const uint64_t index = index_row_bytes(s, set) * (uint64_t) set.context, need = m.work_bytes + index + kGraphs;
    if (need + set.reserve > free) {
        m.refusal = "--max-context " + std::to_string(set.context) + " needs " + std::to_string(need / kMiB) +
                    " MiB beside the weights, " + std::to_string(free / kMiB) + " MiB free with a " +
                    std::to_string(set.reserve / kMiB) +
                    " MiB reserve; lower --max-context or keep fewer positions' rows on the card (--kv-resident)";
        return m;
    }
    // experts are staged from the RAM copy, which the profile fills
    if (set.ram_budget > 0 && have_profile && s.blob_bytes % 16 == 0)
        m.staging_slots = staging_slots(s);
    if (set.read_rows == 0) return m;
    // a prompt read borrows a layer's worth of expert slots; its other buffers are its own where they fit, else they go in
    // the head's memory, idle through a read
    m.read_bytes = next::measure([&](Cursor& c) { (void) lay_read(s, w, set, c); });
    const uint64_t beside = m.work_bytes + index + (uint64_t) s.experts * (uint64_t) slot_stride(s) + set.reserve +
                            (uint64_t) m.staging_slots * (uint64_t) moe_stage_stride((int64_t) s.blob_bytes);
    if (beside + m.read_bytes + kBlas <= free) m.read = ReadPlace::Own;
    else if (beside <= free && m.read_bytes <= w.head.bytes()) m.read = ReadPlace::InHead;
    return m;
}

int64_t slots_in(const Spec& s, uint64_t room, uint64_t granule) {
    const uint64_t whole = room / granule * granule;
    return whole <= (uint64_t) kReadPast ? 0 : (int64_t) ((whole - (uint64_t) kReadPast) / (uint64_t) slot_stride(s));
}

TierPlan plan_tier(const Spec& s, const Settings& set, uint64_t room, uint64_t elastic, uint64_t granule) {
    const int64_t live = (int64_t) (s.moe_layers + (set.drafts > 0 ? 1 : 0)) * s.experts;
    const int64_t most = set.expert_slots > 0 ? std::min(set.expert_slots, live) : live;
    TierPlan t;
    t.slots = std::min(slots_in(s, room, granule), most);
    t.least = std::min(slots_in(s, room - std::min(room, elastic), granule), t.slots);
    return t;
}

int64_t cells_for(int64_t pos, int64_t context) { return std::min(context, (pos + kAhead + kStep - 1) / kStep * kStep); }

int64_t room_from(int64_t pos, int64_t context) {
    const int64_t cells = cells_for(pos, context);
    return cells >= context ? INT32_MAX : cells - kAhead - pos + 1;
}

int64_t keys_bound(int64_t last, int64_t context) {
    int64_t keys = 1024;
    while (keys < last + 1) keys *= 2;
    return std::min(keys, context);
}

}  // namespace basalt::mistral5
