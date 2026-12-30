// src/models/qwen4exp/next/calc/memory.cpp - see memory.hpp.
#include "models/qwen4exp/next/calc/memory.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

using next::Cursor;
using next::take;

namespace {

constexpr uint64_t kPrograms = 96 * next::kMiB;

int64_t blocks_of(int64_t rows, int64_t cols) { return (int64_t) bk::native_q8_1_bytes((int) cols, (int) rows); }

DraftScratch lay_draft(const Spec& s, const Settings& set, const Scratch& window, Cursor& c) {
    const int64_t R = set.rows, S = R + set.drafts, E = s.width, K = s.used;
    const bk::QsaShapes a = attention_shapes(s);
    DraftScratch d;
    d.s = window;
    d.s.streams = take<float>(c, R * s.hyper()), d.s.logits = take<float>(c, s.vocab);
    d.io = take<int32_t>(c, draft_inputs_size(s, set));
    d.tokens = d.io, d.row = d.tokens + R, d.step = d.row + 2, d.pos = d.step + S * bk::kStepCount;
    d.from_embedding = take<float>(c, R * E), d.from_streams = take<float>(c, R * s.hyper()), d.streams_normed = take<float>(c, R * s.hyper());
    d.side_blocks = take<uint8_t>(c, blocks_of(kDraftColumns, E)), d.row_blocks = take<uint8_t>(c, blocks_of(1, E));
    d.s.chosen_cells = (int64_t) next::round_up((uint64_t) set.draft_reach, 64);
    d.cells = take<int32_t>(c, d.s.chosen_cells);
    d.s.attn_work = take<float>(c, (int64_t) bk::qsa_decode_attn_scratch_floats(d.s.chosen_cells, a));
    d.group = take<unsigned long long>(c, K), d.group_start = take<int32_t>(c, K + 1), d.group_counts = take<int32_t>(c, 4);
    d.group_dst = take<int32_t>(c, K), d.group_row = take<int32_t>(c, K);
    d.picked = take<int32_t>(c, 1), d.chance = take<float>(c, 1);
    return d;
}

Records lay_records(const Spec& s, int rows, Cursor& c) {
    const int64_t R = rows, D = s.delta_layers * R, A = s.attn_layers;
    Records o;
    o.rows = rows;
    o.conv_in = take<float>(c, D * s.conv_cols()), o.conv_out = take<float>(c, D * s.conv_cols());
    o.gates = take<float>(c, D * s.delta_heads), o.betas = take<float>(c, D * s.delta_heads);
    o.idx_keys = take<float>(c, A * R * kIdxDim), o.idx_tails = take<float>(c, A * (attention_shapes(s).idx_block - 1) * kIdxDim);
    o.ngram = take<float>(c, R * s.hyper() * kNgramPast);
    o.commit = take<int32_t>(c, 2 + R);
    o.claims = take<bk::CommitCtl>(c, 1);
    return o;
}

State lay_state(const Spec& s, const Settings& set, Cursor& c) {
    const bk::QsaShapes a = attention_shapes(s);
    State o;
    o.cells = cache_cells(s, set);
    o.pages = take<int32_t>(c, o.cells / a.page_size);
    for (int i = 0; i < s.attn_layers; ++i) {
        KvCache k;
        k.tail = take<float>(c, (a.idx_block - 1) * kIdxDim), k.dead = take<float>(c, kIdxDim), k.block_pos = take<int32_t>(c, 1);
        o.kv.push_back(k);
    }
    o.delta = take<float>(c, s.delta_layers * s.delta_floats());
    o.ngram = take<float>(c, s.hyper() * kNgramPast);
    return o;
}

}  // namespace

bk::QsaShapes attention_shapes(const Spec& s) {
    bk::QsaShapes a = bk::qsa_real_shapes();
    a.n_head = s.heads, a.n_head_kv = kKvHeads, a.head_dim = kHeadDim, a.idx_n_head = kIdxHeads, a.idx_dim = kIdxDim;
    return a;
}

int64_t draft_inputs_size(const Spec& s, const Settings& set) {
    return set.rows + 2 + (set.rows + set.drafts) * (int64_t) (bk::kStepCount + s.heads);
}

int64_t cache_cells(const Spec& s, const Settings& set) {
    return (int64_t) next::round_up((uint64_t) set.context, (uint64_t) attention_shapes(s).page_size);
}

Scratch lay_scratch(const Spec& s, const Settings& set, Cursor& c) {
    const int64_t R = set.rows, E = s.width, P = R * s.used;
    const bk::QsaShapes a = attention_shapes(s);
    Scratch o;
    o.rows = set.rows;
    o.tokens = take<int32_t>(c, R), o.step = take<int32_t>(c, R * bk::kStepCount);
    o.pos = take<int32_t>(c, R * (s.heads + kKvHeads + kIdxHeads)), o.pos_k = o.pos + R * s.heads, o.pos_i = o.pos_k + R * kKvHeads;
    for (float** p : {&o.embedded, &o.mixed, &o.update, &o.shared, &o.ngram, &o.ngram_value, &o.final}) *p = take<float>(c, R * E);
    for (float** p : {&o.streams, &o.normed, &o.ngram_key}) *p = take<float>(c, R * s.hyper());
    for (float** p : {&o.mixer_inject, &o.ffn_inject, &o.rms}) *p = take<float>(c, R * kStreams);
    o.ngram_work = take<float>(c, 2 * R * s.hyper());
    o.low = take<float>(c, R * s.rank);
    o.blocks = take<uint8_t>(c, blocks_of(std::max<int64_t>(R, kDraftColumns), std::max<int64_t>({E, s.value_cols(), s.q_cols()})));
    o.z = take<float>(c, R * s.value_cols());
    o.q_gate = take<float>(c, 2 * R * s.q_cols()), o.q = take<float>(c, R * s.q_cols());
    o.k = take<float>(c, R * s.kv_cols()), o.v = take<float>(c, R * s.kv_cols());
    o.idx_q = take<float>(c, R * kIdxHeads * kIdxDim);
    o.idx_blocks = cache_cells(s, set) / a.idx_block + 2, o.chosen_cells = bk::qsa_selection_width(bk::kTopkMaxCells, a);
    o.scores = take<float>(c, R * o.idx_blocks), o.chosen = take<int32_t>(c, R * o.chosen_cells);
    o.attn_work = take<float>(c, R * (int64_t) bk::qsa_decode_attn_scratch_floats(o.chosen_cells, a));
    o.attended = take<float>(c, R * s.q_cols()), o.gated = take<float>(c, R * s.q_cols());
    o.route = take<float>(c, R * s.experts), o.share = take<float>(c, P), o.ids = take<int32_t>(c, P);
    o.expert_blocks = take<uint8_t>(c, blocks_of(R, E)), o.shared_blocks = take<uint8_t>(c, blocks_of(R, std::max(E, (int64_t) s.ff)));
    o.expert_work = reinterpret_cast<float*>(take<uint8_t>(c, (int64_t) bk::native_expert_scratch_bytes(P, s.ff)));
    o.pairs = take<float>(c, P * E);
    o.shared_hidden = take<float>(c, R * s.ff), o.shared_up = take<float>(c, R * s.ff), o.shared_gate = take<float>(c, R);
    o.logits = take<float>(c, R * s.vocab);
    return o;
}

Work lay_work(const Spec& s, const Settings& set, Cursor& c) {
    Work w;
    w.window = lay_scratch(s, set, c);
    if (set.drafts > 0) w.draft = lay_draft(s, set, w.window, c);
    w.records = lay_records(s, set.rows, c);
    w.state = lay_state(s, set, c);
    return w;
}

ExpertTables lay_tables(const Spec& s, const Settings& set, int64_t slots, int staging, Cursor& c) {
    const int64_t layers = (int64_t) s.layers.size(), all = layers * s.experts;
    ExpertTables t;
    t.slot = take<int32_t>(c, all), t.card = take<unsigned long long>(c, all), t.slot_at = take<unsigned long long>(c, slots);
    t.plan = take<bk::DmPlan>(c, 1);
    t.arrivals = take<unsigned>(c, 16), t.tail_sync = take<unsigned>(c, bk::kDmCap + 2), t.cpu_seen = take<unsigned>(c, 1);
    t.ring_blocks = take<uint8_t>(c, blocks_of(set.rows, s.width));
    if (staging == 0) return t;
    t.stride = bk::dec_moe_stage_stride((int64_t) s.max_blob);
    t.ram = take<unsigned long long>(c, all), t.share = take<int32_t>(c, layers * (bk::kDmCap + 1));
    t.staging = take<uint8_t>(c, staging * t.stride);
    return t;
}

Exchange lay_exchange(const Spec& s, const Settings& set, Cursor& m) {
    const int64_t R = set.rows, E = s.width, L = (int64_t) s.layers.size();
    Exchange x;
    x.tokens = take<int32_t>(m, R), x.step = take<int32_t>(m, R * bk::kStepCount);
    x.pos = take<int32_t>(m, R * (s.heads + kKvHeads + kIdxHeads));
    x.commit = take<int32_t>(m, 3 + R);
    x.ngram = take<float>(m, R * E);
    for (uint32_t** p : {&x.ngram_in, &x.done, &x.begun, &x.rung}) *p = take<uint32_t>(m, 1);
    x.results = take<float>(m, R * s.used * E);
    x.rings = take<bk::DmRing>(m, L);
    x.inputs = take<float>(m, L * R * E), x.input_blocks = take<uint8_t>(m, L * blocks_of(R, E));
    x.picks = take<int32_t>(m, R), x.chances = take<float>(m, R);
    x.drafted = take<int32_t>(m, set.drafts), x.draft_chances = take<float>(m, set.drafts);
    return x;
}

uint8_t* blocks_of_inputs(const Spec& s, const Exchange& io, int most_rows, int layer) {
    return io.input_blocks + layer * blocks_of(most_rows, s.width);
}

uint64_t beside_tier(const Settings& set, uint64_t ram_copy) { return set.reserve + kPrograms + core::pin_mapping_bytes(ram_copy); }

GrowingArrays cache_arrays(const Spec& s, const Settings& set) {
    const bk::QsaShapes a = attention_shapes(s);
    const uint64_t values = (uint64_t) (a.page_size * a.n_head_kv * a.head_dim), key = (uint64_t) kIdxDim * 4;
    GrowingArrays g;
    const auto cache = [&](bool indexed) {
        if (set.kv == KvFmt::Int8) g.page.insert(g.page.end(), {values, values, values / bk::KV_Q8_GROUP * 2, values / bk::KV_Q8_GROUP * 2});
        else g.page.insert(g.page.end(), {values * 2, values * 2});
        if (indexed) g.page.push_back((uint64_t) (a.page_size / a.idx_block) * key);
        g.past.resize(g.page.size(), 0);
        if (indexed) g.past.back() = 2 * key;   // the block being filled and the one a window may open after it
    };
    for (int i = 0; i < s.attn_layers; ++i) cache(true);
    if (set.drafts > 0) cache(false);
    const uint64_t table = (uint64_t) (a.page_size * (a.n_rot / 2)) * 4;
    g.page.insert(g.page.end(), {table, table});
    g.past.resize(g.page.size(), 0);
    return g;
}

State bind_caches(State st, const Settings& set, const std::vector<uint8_t*>& at) {
    size_t i = 0;
    const auto next = [&]<class T>(T*& p) { p = reinterpret_cast<T*>(at[i++]); };
    const auto cache = [&](KvCache& k, bool indexed) {
        if (set.kv == KvFmt::Int8) next(k.k_codes), next(k.v_codes), next(k.k_scales), next(k.v_scales);
        else next(k.k), next(k.v);
        if (indexed) next(k.pooled);
    };
    for (KvCache& k : st.kv) cache(k, true);
    if (set.drafts > 0) cache(st.draft_kv, false);
    next(st.cos), next(st.sin);
    return st;
}

}  // namespace basalt::qwen4exp
