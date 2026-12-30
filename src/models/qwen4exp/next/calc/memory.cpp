// src/models/qwen4exp/next/calc/memory.cpp - see memory.hpp.
#include "models/qwen4exp/next/calc/memory.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "models/qwen4exp/next/calc/expert_rows.hpp"
#include "models/qwen4exp/next/calc/kv_rows.hpp"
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
    d.act_scales = take<float>(c, E / 32);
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
    if (set.pictures) o.places = take<int32_t>(c, o.cells * 3);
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
    o.ngram_work = take<float>(c, 2 * R * s.hyper()), o.ngram_blocks = take<uint8_t>(c, blocks_of(R, E));
    o.low = take<float>(c, R * s.rank);
    o.blocks = take<uint8_t>(c, blocks_of(std::max<int64_t>(R, kDraftColumns), std::max<int64_t>({E, s.value_cols(), s.q_cols()})));
    o.z = take<float>(c, R * s.value_cols()), o.value = take<float>(c, R * s.value_cols());
    o.q_gate = take<float>(c, 2 * R * s.q_cols()), o.q = take<float>(c, R * s.q_cols());
    o.k = take<float>(c, R * s.kv_cols()), o.v = take<float>(c, R * s.kv_cols());
    o.idx_q = take<float>(c, R * kIdxHeads * kIdxDim);
    o.idx_blocks = cache_cells(s, set) / a.idx_block + 2, o.chosen_cells = bk::qsa_selection_width(bk::kTopkMaxCells, a);
    o.scores = take<float>(c, R * o.idx_blocks), o.chosen = take<int32_t>(c, R * o.chosen_cells);
    o.attn_work = take<float>(c, R * (int64_t) bk::qsa_decode_attn_scratch_floats(o.chosen_cells, a));
    o.attended = take<float>(c, R * s.q_cols()), o.gated = take<float>(c, R * s.q_cols());
    o.route = take<float>(c, R * s.experts), o.share = take<float>(c, P), o.ids = take<int32_t>(c, P);
    o.expert_blocks = take<uint8_t>(c, blocks_of(R, E)), o.shared_blocks = take<uint8_t>(c, blocks_of(R, std::max(E, (int64_t) s.ff)));
    o.expert_work = reinterpret_cast<float*>(take<uint8_t>(c, (int64_t) std::max<uint64_t>(bk::native_expert_scratch_bytes(P, s.ff),
                                                                                           bk::moe_hit_grouped_scratch_bytes(P, E, s.ff))));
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

namespace {

/// A chunk's experts: their routing, the shared one's buffers, and those of a batch of pairs.
void lay_read_experts(const Spec& s, int64_t R, ReadBuffers& o, Cursor& r) {
    constexpr int kBatchPairs = 16384;
    const int64_t E = s.width, P = R * s.used;
    o.route = take<float>(r, R * s.experts), o.share = take<float>(r, P);
    o.ids = take<int32_t>(r, P), o.pair_at = take<int32_t>(r, P), o.row_of = take<int32_t>(r, P);
    o.shared_gate = take<float>(r, R * s.ff), o.shared_up = take<float>(r, R * s.ff), o.shared_hidden = take<uint16_t>(r, R * s.ff);
    o.shared = take<float>(r, R * E), o.shared_weight = take<float>(r, R), o.pairs = take<float>(r, P * E);
    const int64_t B = o.batch_pairs = (int) std::min(P, std::max<int64_t>(R, kBatchPairs));
    o.hidden = take<uint16_t>(r, B * s.ff);
    namespace fp4 = prefill::fp4;
    if (!on_fp4_cores(s)) {
        o.inputs = take<uint16_t>(r, B * E), o.ups = take<float>(r, B * 2 * s.ff);
        o.expert_up = take<uint16_t>(r, 2ll * s.ff * E), o.expert_down = take<uint16_t>(r, E * s.ff);
        return;
    }
    o.first_pair = take<int32_t>(r, s.experts + 1), o.blob_at = take<unsigned long long>(r, s.experts);
    o.input_codes = take<uint8_t>(r, (int64_t) fp4::token_bytes(R, 2 * E)), o.input_scales = take<float>(r, R);
    for (int32_t** at : {&o.batch_pair, &o.batch_tile, &o.batch_block}) *at = take<int32_t>(r, kExpertsTogether + 1);
    o.hidden_codes = take<uint8_t>(r, (int64_t) fp4::a4_bytes(B, 2 * s.ff, kExpertsTogether));
    o.hidden_scales = take<float>(r, (int64_t) fp4::scale_count(B, kExpertsTogether));
}

}  // namespace

ReadBuffers lay_read(const Spec& s, const Settings& set, int rows, int64_t group, bool several, Cursor& c) {
    const int64_t R = rows, E = s.width, V = s.value_cols();
    const bk::QsaShapes a = attention_shapes(s);
    ReadBuffers o;
    o.rows = rows;
    o.tokens = take<int32_t>(c, group + 1), o.step = take<int32_t>(c, group * bk::kStepCount);
    o.streams[0] = take<float>(c, R * s.hyper());
    if (several) o.streams[1] = take<float>(c, R * s.hyper());
    o.rms = take<float>(c, R * kStreams), o.mixed = take<uint16_t>(c, R * E),
    o.mixed_bf16 = s.plain == kTypeBf16 ? take<uint16_t>(c, R * E) : nullptr, o.update = take<float>(c, R * E), o.inject = take<float>(c, R * kStreams);
    o.wide_values = 32ll << 20, o.wide = take<uint16_t>(c, o.wide_values);
    o.blas.work = take<uint8_t>(c, (int64_t) kProductWork), o.blas.work_bytes = kProductWork;
    if (splits_kv(set)) {
        const auto rows_of = [&](RowFmt f) {
            const int64_t heads = cache_cells(s, set) * kKvHeads;
            return KvRows{f, take<uint8_t>(c, heads * (int64_t) row_bytes(f)), scale_bytes(f) > 0 ? take<uint16_t>(c, heads * (int64_t) scale_bytes(f) / 2) : nullptr};
        };
        o.whole_k = rows_of(set.kv.keys), o.whole_v = rows_of(set.kv.values);
    }

    uint64_t end = c.at;
    const Cursor start = c;
    const auto step = [&](auto&& lay) {
        Cursor at = start;
        lay(at);
        end = std::max(end, at.at);
    };
    step([&](Cursor& r) {
        o.normed = take<uint16_t>(r, R * s.hyper());
        o.low = take<float>(r, R * s.rank), o.low16 = take<uint16_t>(r, R * s.rank), o.gates = take<float>(r, R * s.hyper());
    });
    step([&](Cursor& r) {
        o.qkv = take<float>(r, R * s.conv_cols()), o.z = take<float>(r, R * V), o.alpha_beta = take<float>(r, 2 * R * s.delta_heads);
        o.gate = take<float>(r, R * s.delta_heads), o.beta = take<float>(r, R * s.delta_heads);
        o.conv = take<float>(r, R * s.conv_cols()), o.value = take<float>(r, R * V), o.value16 = take<uint16_t>(r, R * V);
    });
    step([&](Cursor& r) {
        o.q_gate = take<float>(r, 2 * R * s.q_cols()), o.q = take<float>(r, R * s.q_cols());
        o.k = take<float>(r, R * s.kv_cols()), o.v = take<float>(r, R * s.kv_cols());
        o.idx_k = take<float>(r, R * kIdxDim), o.idx_q = take<float>(r, R * kIdxHeads * kIdxDim);
        o.idx_blocks = cache_cells(s, set) / a.idx_block + 2, o.chosen_cells = bk::qsa_selection_width(bk::kTopkMaxCells, a);
        o.scores = take<float>(r, kSelectRows * o.idx_blocks), o.chosen = take<int32_t>(r, R * o.chosen_cells);
        o.attended_bytes = std::max((uint64_t) (R * s.q_cols()) * 4, bk::two_pass::layout(kSelectRows, o.idx_blocks).total);
        o.attended = reinterpret_cast<float*>(take<uint8_t>(r, (int64_t) o.attended_bytes));
        o.gated = take<uint16_t>(r, R * s.q_cols());
    });
    step([&](Cursor& r) { lay_read_experts(s, R, o, r); });
    step([&](Cursor& r) { (void) take<uint8_t>(r, (int64_t) ngram_row_bytes(s) + 4096); });   // (a row at least)
    o.region = reinterpret_cast<uint8_t*>(start.at), o.region_bytes = end - start.at;
    c.at = end;
    return o;
}

ReadExchange lay_read_exchange(const Spec& s, int rows, Cursor& m) {
    const int64_t P = (int64_t) rows * s.used;
    ReadExchange x;
    x.ids = take<int32_t>(m, P), x.pair_at = take<int32_t>(m, P), x.row_of = take<int32_t>(m, P);
    x.first_pair = take<int32_t>(m, s.experts + 1), x.blob_at = take<unsigned long long>(m, s.experts);
    return x;
}

uint8_t* blocks_of_inputs(const Spec& s, const Exchange& io, int most_rows, int layer) {
    return io.input_blocks + layer * blocks_of(most_rows, s.width);
}

uint64_t beside_tier(const Settings& set, uint64_t ram_copy) { return set.reserve + kPrograms + core::pin_mapping_bytes(ram_copy); }

GrowingArrays cache_arrays(const Spec& s, const Settings& set) {
    const bk::QsaShapes a = attention_shapes(s);
    const uint64_t rows = (uint64_t) (a.page_size * a.n_head_kv), key = (uint64_t) kIdxDim * 4;
    GrowingArrays g;
    const auto cache = [&](KvForm f, bool indexed) {
        for (const uint64_t row : {row_bytes(f.keys), row_bytes(f.values), scale_bytes(f.keys), scale_bytes(f.values)})
            if (row > 0) g.page.push_back(rows * row);
        g.on_card.resize(g.page.size(), indexed ? set.kv_on_card : set.context);
        if (indexed) g.page.push_back((uint64_t) (a.page_size / a.idx_block) * key);
        g.on_card.resize(g.page.size(), set.context);
        g.past.resize(g.page.size(), 0);
        if (indexed) g.past.back() = 2 * key;   // the block being filled and the one a window may open after it
    };
    for (int i = 0; i < s.attn_layers; ++i) cache(set.kv, true);
    if (set.drafts > 0) cache(draft_form(set.kv), false);
    const uint64_t table = (uint64_t) (a.page_size * (a.n_rot / 2)) * 4;
    g.page.insert(g.page.end(), {table, table});
    g.past.resize(g.page.size(), 0), g.on_card.resize(g.page.size(), set.context);
    return g;
}

State bind_caches(State st, const Settings& set, const std::vector<uint8_t*>& at) {
    size_t i = 0;
    const auto next = [&]<class T>(T*& p) { p = reinterpret_cast<T*>(at[i++]); };
    const auto cache = [&](KvCache& k, KvForm f, bool indexed) {
        k.k.fmt = f.keys, k.v.fmt = f.values;
        next(k.k.at), next(k.v.at);
        for (KvRows* r : {&k.k, &k.v})
            if (scale_bytes(r->fmt) > 0) next(r->scales);
        if (indexed) next(k.pooled);
    };
    for (KvCache& k : st.kv) cache(k, set.kv, true);
    if (set.drafts > 0) cache(st.draft_kv, draft_form(set.kv), false);
    next(st.cos), next(st.sin);
    return st;
}

}  // namespace basalt::qwen4exp
