// src/models/qwen4exp/next/calc/read.cpp - see read.hpp.
#include "models/qwen4exp/next/calc/read.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/exl3_native.hpp"
#include "basalt/kernels/fp8block.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/f16_bf16.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "models/qwen4exp/next/calc/parts.hpp"
#include "models/qwen4exp/next/calc/state.hpp"
#include "next/calc/memory.hpp"

#include <algorithm>

namespace basalt::qwen4exp {

namespace pk = basalt::prefill;
using next::kHere;
using next::on;
using next::Program;
using next::Way;

namespace {

constexpr auto kDeltaConvolution = static_cast<void (*)(float*, const float*, const float*, float*, int64_t, void*, int)>(&bk::gdn_conv);
constexpr int kMixGroup = 32;   // codes of an 8-bit matrix with one scale

/// Steps over the rows of a chunk, appended to `p`.
struct Reading {
    const Card& c;
    const ReadBuffers& b;
    const ChunkAt& at;
    Program& p;

    next::On main() const { return on(p, kMain); }
    float* streams() const { return b.streams[at.half]; }
    bool f16() const { return c.spec.plain == kTypeF16; }   ///< the streams' reads in the format of the pack's 16-bit matrices

    void product(const uint16_t* w, const uint16_t* x, float* y, int64_t rows, int64_t n, int64_t k, int64_t ldy = 0,
                 bk::W16 fmt = bk::W16::F16) const {
        main().launch<&bk::row_product>(b.blas, bk::RowProduct{x, w, y, rows, n, k, ldy, fmt, 0.f});
    }
    /// y [rows][m.rows] = x [rows][m.cols] . m^T, a quantized matrix a slice of its rows at a time; x in the format taken().
    void product(const Matrix& m, const uint16_t* x, float* y, int64_t rows, int64_t ldy = 0) const {
        if (m.plain()) return product(m.w16(), x, y, rows, m.rows, m.cols, ldy, plain_format(m));
        const int64_t slice = b.wide_values / m.cols / 128 * 128;   // (EXL3's rotations span 128 rows)
        for (int64_t r = 0; r < m.rows; r += slice) {
            const int64_t n = std::min(slice, m.rows - r);
            if (bk::exl3n::is_type(m.type))
                main().launch<&bk::exl3n::dequant_rows>(m.type, m.w, b.wide, false, (int) m.cols, (int) m.rows, (int) r, (int) n);
            else main().launch<&bk::dequant_f16>(m.type, m.w, r, n, m.cols, b.wide);
            product(b.wide, x, y + r, rows, n, m.cols, ldy > 0 ? ldy : m.rows);
        }
    }
    /// The `n` F16 values at `x` as a product with `m` takes them: a matrix of BF16 values takes BF16 ones.
    const uint16_t* taken(const Matrix& m, uint16_t* x, int64_t n) const {
        if (m.type == kTypeBf16) main().launch<&bk::f16_to_bf16_inplace>(x, n);
        return x;
    }
    void narrow(const Matrix& m, const float* x, uint16_t* to, int64_t n) const {
        if (m.type == kTypeBf16) main().launch<&pk::to_bf16>(x, to, n, kHere, nullptr);
        else main().launch<&pk::to_f16>(x, to, n);
    }
    /// The half's input for a product with `m`.
    const uint16_t* mixed(const Matrix& m) const { return m.type == kTypeBf16 ? b.mixed_bf16 : b.mixed; }
    void product(const Mix& m, int rows_of_m, int cols, const uint16_t* x, float* y, int64_t rows) const {
        bk::Hc8View v;
        v.q = m.codes, v.s = m.scales, v.rows = rows_of_m, v.cols = cols, v.srow = (int) next::round_up((uint64_t) (cols / kMixGroup), 8);
        v.bytes = m.bytes, v.owned = true;
        if (f16()) main().launch<&bk::hc8_dequant_f16>(v, 0, rows_of_m, b.wide);
        else main().launch<&bk::hc8_dequant_bf16>(v, 0, rows_of_m, b.wide);
        product(b.wide, x, y, rows, rows_of_m, cols, 0, f16() ? bk::W16::F16 : bk::W16::Bf16);
    }

    /// A half's input and inject weights from `from`'s rows; `whole`: the input unrounded too, or null.
    void read(const Read& r, float* from, int rows, bool normed, uint16_t* norms, float* low, uint16_t* low16, float* gates, float* whole = nullptr) const {
        const int hyper = (int) c.spec.hyper();
        if (!normed) main().launch<&pk::gr_norm_rs>(from, r.norm, kEps, b.rms, norms, f16(), rows, kHere, nullptr);
        product(r.down, c.spec.rank, hyper, norms, low, rows);
        main().launch<&pk::gr_silu>(low, low16, f16(), rows, kHere, nullptr);
        product(r.up, hyper, c.spec.rank, low16, gates, rows);
        main().launch<&pk::gr_mix_r>(from, b.rms, r.norm, gates, whole, b.mixed_bf16, rows, kHere, b.mixed, nullptr);
        if (r.inject_whole.w != nullptr) product(r.inject_whole, norms, b.inject, rows);
    }
    void read(const Read& r, bool normed, float* whole = nullptr) const { read(r, streams(), at.rows, normed, b.normed, b.low, b.low16, b.gates, whole); }
    /// The half's update into the streams, with the norm of the read after it where nothing comes between.
    void write(const Read* next) const {
        if (next == nullptr) return main().launch<&pk::gr_write>(streams(), b.update, b.inject, kStreams, at.rows);
        main().launch<&pk::gr_write_norm_rs>(streams(), b.update, b.inject, kStreams, next->norm, kEps, b.rms, b.normed, f16(), at.rows, kHere, nullptr);
    }

    /// What the layer's mixer left up to the end of `x`, where it is kept.
    void keep(const next::Stretch& x, int layer) const {
        if (x.save == nullptr) return;
        const Program saved = state_program(c.spec, c.state, x.save, true, layer);
        p.insert(p.end(), saved.begin(), saved.end());
    }

    void delta_net(const LayerWeights& layer, int index) const {
        const Spec& s = c.spec;
        const DeltaNetWeights& w = layer.delta;
        const int heads = s.delta_heads;
        const int64_t across = s.conv_cols(), V = s.value_cols();
        float* const state = c.state.delta + layer.layer.state * s.delta_floats();
        product(w.qkv, mixed(w.qkv), b.qkv, at.rows);
        product(w.z, mixed(w.z), b.z, at.rows);
        product(w.alpha, mixed(w.alpha), b.alpha_beta, at.rows, 2 * heads);
        product(w.beta, mixed(w.beta), b.alpha_beta + heads, at.rows, 2 * heads);
        main().launch<&bk::gdn_gates>(b.alpha_beta, w.dt, w.a, b.gate, b.beta, at.rows, kHere, heads);
        for (const next::Stretch& x : at.stretches) {
            const int64_t f = x.first;
            main().launch<kDeltaConvolution>(state + s.delta_state(), b.qkv + f * across, w.conv, b.conv + f * across, x.rows, kHere, heads);
            // (the convolution's input is the recurrence's scratch)
            main().launch<&bk::gdn_recurrence>(state, b.conv + f * across, b.gate + f * heads, b.beta + f * heads, b.z + f * V, w.norm, kEps,
                                               b.qkv + f * across, b.value + f * V, b.value16 + f * V, x.rows, kHere, bk::GdnGate::Sigmoid, nullptr,
                                               nullptr, nullptr, heads);
            keep(x, index);
        }
        product(w.out, taken(w.out, b.value16, at.rows * V), b.update, at.rows);
    }

    void turn(float* heads, int64_t n, RowFmt kept) const {
        if (rotated(kept)) main().launch<&bk::fwht256_cuda>(heads, heads, n);
    }
    /// Rows of keys and of values into a cache's, both of one format.
    void append(const float* k, const float* v, int64_t rows, int64_t pos, const KvRows& keys, const KvRows& values) const {
        const bk::QsaShapes a = attention_shapes(c.spec);
        if (rotated(keys.fmt))
            main().launch<&bk::kv_append_q4>(keys.at, values.at, c.state.pages, pos, rows, k, v, a, kHere, nullptr, nullptr, keys.fmt == RowFmt::Nvfp4);
        else
            main().launch<&pk::kv_append>(k, v, rows, pos, c.state.pages, a.page_size, halves(keys), halves(values), codes(keys), codes(values),
                                          keys.scales, values.scales, kHere, nullptr, nullptr);
    }
    void keys_in(float* k, float* v, int64_t rows, int64_t pos, const KvCache& to) const {
        turn(k, rows * kKvHeads, to.k.fmt), turn(v, rows * kKvHeads, to.v.fmt);
        if (to.k.fmt == to.v.fmt) return append(k, v, rows, pos, to.k, to.v);
        append(k, k, rows, pos, to.k, to.k), append(v, v, rows, pos, to.v, to.v);
    }
    void attention(const LayerWeights& layer, int index) const {
        const Spec& s = c.spec;
        const AttentionWeights& w = layer.attn;
        KvCache cache = c.state.kv[(size_t) layer.layer.state];
        if (b.whole_k.at != nullptr) cache.k = b.whole_k, cache.v = b.whole_v;
        const bk::QsaShapes a = attention_shapes(s);
        const int64_t T = at.rows;
        product(w.k, mixed(w.k), b.k, T);
        product(w.v, mixed(w.v), b.v, T);
        product(w.q, mixed(w.q), b.q_gate, T);
        product(w.idx_k, mixed(w.idx_k), b.idx_k, T);
        product(w.idx_q, mixed(w.idx_q), b.idx_q, T);
        main().launch<&pk::rms_rows>(b.k, w.k_norm, T * kKvHeads, kHeadDim, kHeadDim, kEps);
        main().launch<&pk::rope>(b.k, T, kKvHeads, kHeadDim, s.kv_cols(), at.pos, c.rope);
        keys_in(b.k, b.v, T, at.pos, cache);
        main().launch<&pk::split_q>(b.q_gate, b.q, T);
        main().launch<&pk::rms_rows>(b.q, w.q_norm, T * s.heads, kHeadDim, kHeadDim, kEps);
        main().launch<&pk::rope>(b.q, T, s.heads, kHeadDim, s.q_cols(), at.pos, c.rope);
        turn(b.q, T * s.heads, cache.k.fmt);
        main().launch<&pk::rms_rows>(b.idx_q, w.idx_q_norm, T * kIdxHeads, kIdxDim, kIdxDim, kEps);
        main().launch<&pk::rope>(b.idx_q, T, kIdxHeads, kIdxDim, (int64_t) kIdxHeads * kIdxDim, at.pos, c.rope);
        const bk::QsaIndexerBuffers keys{cache.tail, cache.dead, cache.pooled, cache.block_pos};
        for (const next::Stretch& x : at.stretches) {
            main().launch<&bk::native_qsa_indexer_append_batch>(b.idx_k + (int64_t) x.first * kIdxDim, x.rows, at.pos + x.first, 0, w.idx_k_norm, kEps,
                                                                keys, a, c.state.cells, c.rope);
            keep(x, index);
        }
        select(cache, a);
        const int32_t* const step = b.step + at.row * bk::kStepCount;
        main().launch<&bk::qsa_prompt_attn_batch>(b.q, pools(c.state, cache), b.chosen, step, b.chosen_cells, a, b.attended, T);
        turn(b.attended, T * s.heads, cache.v.fmt);
        main().launch<&pk::gate_attn>(b.attended, b.q_gate, b.gated, T);
        product(w.out, taken(w.out, b.gated, T * s.q_cols()), b.update, T);
    }
    /// The cells each row attends to. From two_pass::kMinBlocks blocks on their scores are bounded first, and only those near
    /// the cut-off computed in full; the choice is the same.
    void select(const KvCache& cache, const bk::QsaShapes& a) const {
        const auto blocks = [&](int64_t row) { return (at.pos + row + 1) / a.idx_block; };   // completed at that row
        const int64_t last = blocks(at.rows - 1);
        const bool bounded = last + 1 >= bk::two_pass::kMinBlocks;
        if (bounded) main().launch<&bk::qsa_two_pass_keys>(cache.pooled, last, kSelectRows, b.idx_blocks, b.attended, b.attended_bytes);
        for (int64_t r = 0; r < at.rows; r += kSelectRows) {
            const int64_t n = std::min<int64_t>(kSelectRows, at.rows - r), active = blocks(r + n - 1) + 1;
            const int32_t* const step = b.step + (at.row + r) * bk::kStepCount;
            const float* const q = b.idx_q + r * kIdxHeads * kIdxDim;
            if (bounded && active >= bk::two_pass::kMinBlocks)
                main().launch<&bk::qsa_block_scores_two_pass>(cache.pooled, cache.dead, q, step, n, kSelectRows, b.idx_blocks, a, b.scores, b.attended,
                                                              b.attended_bytes, kHere, active);
            else
                main().launch<&bk::qsa_block_scores_tc>(cache.pooled, cache.dead, q, step, n, b.idx_blocks, a, b.scores, kHere, active);
            main().launch<&bk::qsa_block_topk>(b.scores, step, n, b.idx_blocks, b.chosen_cells, a, b.chosen + r * b.chosen_cells, kHere, active);
        }
    }

    /// An expert's matrices as F16: b.expert_up, whose rows are the gate's and the up matrix's in turn, and b.expert_down.
    void expert(const bk::cpu::NativeFmt& f, const uint8_t* blob) const {
        const int width = c.spec.width, ff = c.spec.ff;
        if (f.exl3) {
            bk::exl3n::ExpertParts parts;
            std::copy_n(f.x3_suh, 3, parts.suh), std::copy_n(f.x3_svh, 3, parts.svh), std::copy_n(f.x3_tr, 3, parts.tr);
            return main().launch<&bk::exl3n::dequant_expert>(f.gu_type, parts, blob, width, ff, b.expert_up, b.expert_down);
        }
        if (f.fp8) return main().launch<&bk::fp8b::dequant_expert_f16>(width, ff, blob, b.expert_up, b.expert_down);
        const auto* const scales = f.tail > 0 ? reinterpret_cast<const float*>(blob + f.bytes - f.tail) : nullptr;   // the gate's, up's, down's
        main().launch<&bk::iq_dequant_gu_f16>(f.gu_type, blob, blob + f.up_off, ff, width, b.expert_up, kHere, scales, f.up_type);
        main().launch<&bk::iq_dequant_f16>(f.d_type, blob + f.down_off, (int64_t) width * ff, b.expert_down, kHere,
                                           scales == nullptr ? nullptr : scales + 2);
    }
    void shared_expert(const FfnWeights& w) const {
        product(w.gate, mixed(w.gate), b.shared_gate, at.rows);
        product(w.up, mixed(w.up), b.shared_up, at.rows);
        main().launch<&pk::swiglu_pair>(b.shared_gate, b.shared_up, b.shared_hidden, at.rows);
        product(w.down, taken(w.down, b.shared_hidden, (int64_t) at.rows * c.spec.ff), b.shared, at.rows);
        product(w.shared_gate, mixed(w.shared_gate), b.shared_weight, at.rows);
    }
};

}  // namespace

ReadInputs read_inputs(const Spec& s, const int32_t* tokens, int64_t rows, int32_t next, int64_t pos) {
    const bk::QsaShapes a = attention_shapes(s);
    ReadInputs in{{tokens, tokens + rows}, std::vector<int32_t>((size_t) (rows * bk::kStepCount))};
    in.tokens.push_back(next);
    for (int64_t r = 0; r < rows; ++r) bk::qsa_step_fill(in.step.data() + r * bk::kStepCount, pos + r, a);
    return in;
}

Program embed_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, const std::vector<next::Overlay>& pictures) {
    Program p;
    const EmbeddingWeights& e = c.w.embedding;
    on(p, kMain).wait(kRowsOut0 + at.half);   // the buffer's last rows are out
    on(p, kMain).launch<&bk::iq_embed_rows>(e.type, e.rows, e.row_bytes, b.tokens + at.row, at.rows, c.spec.width, b.update, kHere, e.first, e.n_first);
    for (const next::Overlay& o : pictures)
        on(p, kMain).copy(b.update + o.pos * c.spec.width, o.from, (size_t) o.rows * c.spec.width * 4, Way::HostToCard);
    on(p, kMain).launch<&pk::gr_broadcast>(b.update, b.streams[at.half], at.rows);
    return p;
}

Program ngram_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, int first, int rows, const float* from) {
    Program p;
    const Reading r{c, b, at, p};
    const Spec& s = c.spec;
    float* const values = b.update + (int64_t) first * s.width;
    r.main().copy(values, from, (size_t) rows * s.width * 4, Way::HostToCard);
    const auto most = (int) std::max<uint64_t>(1, (b.region_bytes - 4096) / ngram_row_bytes(s));
    for (int i = 0; i < rows; i += most) {
        const int n = std::min(most, rows - i);
        next::Cursor work{(uint64_t) b.region};
        float *const key = next::take<float>(work, n * s.hyper()), *const query = next::take<float>(work, n * s.hyper());
        float *const gated = next::take<float>(work, n * s.hyper()), *const value = next::take<float>(work, (int64_t) n * s.width);
        float* const gate = next::take<float>(work, (int64_t) n * kStreams);
        uint16_t* const half = next::take<uint16_t>(work, (int64_t) n * s.width);
        const auto project = [&](const Matrix& m, float* to) {
            r.narrow(m, values + (int64_t) i * s.width, half, (int64_t) n * s.width);
            r.product(m, half, to, n);
        };
        project(c.w.ngram.key, key), project(c.w.ngram.value, value);
        r.main().launch<&bk::native_ple_postops_batch>(key, r.streams() + (first + i) * s.hyper(), value, c.state.ngram, ngram_weights(c.w.ngram), query,
                                                       gated, gate, n);
    }
    return p;
}

Program mixer_program(const Card& c, const ReadBuffers& b, const ReadExchange& io, const ChunkAt& at, int layer, bool normed) {
    Program p;
    const Reading r{c, b, at, p};
    const LayerWeights& w = c.w.layers[(size_t) layer];
    r.read(w.mixer_read, normed);
    if (w.layer.mixer == Mixer::DeltaNet) r.delta_net(w, layer);
    else r.attention(w, layer);
    r.write(&w.ffn_read);
    if (on_fp4_cores(c.spec)) {   // (the update's rows are free until the experts are through)
        r.read(w.ffn_read, true, b.update);
        r.main().launch<&pk::fp4::quantize_tokens>(b.update, at.rows, c.spec.width, c.spec.width, b.input_codes, b.input_scales, kHere, true);
    } else {
        r.read(w.ffn_read, true);
    }
    const int64_t pairs = (int64_t) at.rows * c.spec.used;
    r.product(w.ffn.router, r.mixed(w.ffn.router), b.route, at.rows);
    r.main().launch<&pk::route>(b.route, b.ids, b.share, at.rows, c.spec.experts);
    r.main().launch<&pk::copy_i32>(io.ids, b.ids, pairs);
    r.main().signal(kRouted);
    r.shared_expert(w.ffn);   // (while the host sorts the rows)
    return p;
}

Program cache_rows_program(const Card& c, const ReadBuffers& b, int layer, int64_t from, int64_t to, bool in) {
    Program p;
    const Layer& l = c.w.layers[(size_t) layer].layer;
    if (l.mixer != Mixer::Attention || b.whole_k.at == nullptr || from == to) return p;
    const KvCache& home = c.state.kv[(size_t) l.state];
    const int64_t page = attention_shapes(c.spec).page_size, first = from / page * page * kKvHeads, end = (to + page - 1) / page * page * kKvHeads;
    // (a kernel takes rows that lie partly on the card, partly in RAM)
    const auto part = [&](void* at_home, void* whole, uint64_t row) {
        float *const x = reinterpret_cast<float*>((uint8_t*) at_home + first * row), *const y = reinterpret_cast<float*>((uint8_t*) whole + first * row);
        if (row > 0) on(p, kMain).launch<&bk::copy_from_mapped>(in ? y : x, in ? x : y, (end - first) * (int64_t) row / 4);
    };
    const auto rows = [&](const KvRows& at_home, const KvRows& whole) {
        part(at_home.at, whole.at, row_bytes(whole.fmt)), part(at_home.scales, whole.scales, scale_bytes(whole.fmt));
    };
    rows(home.k, b.whole_k), rows(home.v, b.whole_v);
    return p;
}

Program order_program(const Spec& s, const ReadBuffers& b, const ReadExchange& io, int rows, int experts) {
    Program p;
    on(p, kMain).launch<&pk::copy_i32>(b.pair_at, io.pair_at, (int64_t) rows * s.used);
    on(p, kMain).launch<&pk::copy_i32>(b.row_of, io.row_of, (int64_t) rows * s.used);
    if (!on_fp4_cores(s)) return p;
    on(p, kMain).copy(b.first_pair, io.first_pair, (size_t) (experts + 1) * 4, Way::HostToCard);
    on(p, kMain).copy(b.blob_at, io.blob_at, (size_t) experts * 8, Way::HostToCard);
    return p;
}

namespace {

/// The batch's experts in one launch a product, read where they are.
Program fp4_batch(const Card& c, const ReadBuffers& b, int layer, int rows, const ExpertBatch& batch) {
    Program p;
    const next::On main = on(p, kMain);
    const Spec& s = c.spec;
    const bk::cpu::NativeFmt& f = s.expert_fmt[(size_t) layer];
    const int n = (int) (batch.last - batch.first);
    main.launch<&pk::fp4::rebase>(b.first_pair + batch.first, n, b.batch_pair);
    main.launch<&pk::fp4::plan_blocks>(b.batch_pair, n, b.batch_tile, b.batch_block);
    pk::fp4::Product up;
    up.n = n, up.blobs = b.blob_at + batch.first, up.blk_off = b.batch_block, up.blocks = pk::fp4::max_blocks(batch.pairs, n), up.two = true;
    up.bounds = b.batch_pair, up.tail_off = f.bytes - f.tail;
    pk::fp4::Product down = up;
    up.w_rows = 2 * s.ff, up.w_cols = s.width, up.swiglu = true;
    up.a4 = b.input_codes, up.gs = b.input_scales, up.ids = b.row_of + batch.first_pair, up.tokens = rows;
    up.dst_f16 = b.hidden, up.ld_dst = s.ff;
    main.launch<&pk::fp4::run>(up);
    main.launch<&pk::fp4::quantize_f16>(b.hidden, b.batch_pair, b.batch_tile, n, b.hidden_codes, b.hidden_scales, s.ff, s.ff, batch.pairs);
    down.w_off = f.down_off, down.w_rows = s.width, down.w_cols = s.ff;
    down.a4 = b.hidden_codes, down.gs = b.hidden_scales, down.tile_off = b.batch_tile;
    down.dst = b.pairs + (int64_t) batch.first_pair * s.width, down.ld_dst = s.width;
    main.launch<&pk::fp4::run>(down);
    return p;
}

/// The batch's experts one after another, each widened to F16.
Program widened_batch(const Card& c, const ReadBuffers& b, int layer, const std::vector<ExpertRows>& list, const ExpertBatch& batch,
                      const std::vector<uint64_t>& blobs) {
    Program p;
    const ChunkAt all{batch.pairs, 0, 0, 0};
    const Reading r{c, b, all, p};
    const Spec& s = c.spec;
    r.main().launch<&pk::gather_rows16>(b.mixed, b.row_of + batch.first_pair, b.inputs, batch.pairs, s.width);
    for (size_t i = batch.first; i < batch.last; ++i) {
        const ExpertRows& e = list[i];
        const int64_t from = e.first - batch.first_pair;
        float* const ups = b.ups + from * 2 * s.ff;
        uint16_t* const hidden = b.hidden + from * s.ff;
        r.expert(s.expert_fmt[(size_t) layer], reinterpret_cast<const uint8_t*>(blobs[i]));
        r.product(b.expert_up, b.inputs + from * s.width, ups, e.count, 2 * s.ff, s.width);
        r.main().launch<&pk::swiglu_interleaved>(ups, hidden, e.count);
        r.product(b.expert_down, hidden, b.pairs + (int64_t) e.first * s.width, e.count, s.width, s.ff);
    }
    return p;
}

}  // namespace

Program batch_program(const Card& c, const ReadBuffers& b, int layer, int rows, const std::vector<ExpertRows>& list, const ExpertBatch& batch,
                      const std::vector<uint64_t>& blobs) {
    return on_fp4_cores(c.spec) ? fp4_batch(c, b, layer, rows, batch) : widened_batch(c, b, layer, list, batch, blobs);
}

bool norms_next(const Weights& w, int layer) {
    return layer + 1 < (int) w.layers.size() && !w.layers[(size_t) layer + 1].layer.ngram && !w.layers[(size_t) layer].steered;
}

Program update_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, int layer, bool norm_next) {
    Program p;
    const Reading r{c, b, at, p};
    r.main().launch<&pk::moe_combine>(b.pairs, b.pair_at, b.share, b.shared, b.shared_weight, b.update, at.rows);
    r.write(norm_next ? &c.w.layers[(size_t) layer + 1].mixer_read : nullptr);
    if (c.w.layers[(size_t) layer].steered)
        r.main().launch<&bk::cvec_apply>(r.streams(), (int64_t) layer, at.rows, c.spec.hyper(), nullptr, 0, nullptr, 0, false);
    return p;
}

Program rows_in_program(const Spec& s, const ReadBuffers& b, const ChunkAt& at, const float* from) {
    Program p;
    on(p, kRowsIn).wait(kRowsOut0 + at.half);   // the buffer's last rows are out
    on(p, kRowsIn).copy(b.streams[at.half], from, (size_t) (at.rows * s.hyper()) * 4, Way::HostToCard);
    on(p, kRowsIn).signal(kRowsIn0 + at.half);
    on(p, kMain).wait(kRowsIn0 + at.half);
    return p;
}

Program rows_out_program(const Spec& s, const ReadBuffers& b, const ChunkAt& at, float* to) {
    Program p;
    on(p, kMain).signal(kComputed0 + at.half);
    on(p, kRowsOut).wait(kComputed0 + at.half);
    on(p, kRowsOut).copy(to, b.streams[at.half], (size_t) (at.rows * s.hyper()) * 4, Way::CardToHost);
    on(p, kRowsOut).signal(kRowsOut0 + at.half);
    return p;
}

Program draft_rows_program(const Card& c, const ReadBuffers& b, const ChunkAt& at, int first, int rows) {
    Program p;
    const Spec& s = c.spec;
    const DraftWeights& w = c.w.draft;
    const EmbeddingWeights& e = c.w.embedding;
    const Reading r{c, b, at, p};
    const int64_t E = s.width, H = s.hyper();
    const auto lay = [&](next::Cursor& work, int64_t n) {
        struct {
            float *side, *across, *low, *gates, *k, *v;
            uint16_t *half, *norms, *low16;
        } o;
        o.side = next::take<float>(work, n * E), o.across = next::take<float>(work, n * H), o.low = next::take<float>(work, n * s.rank);
        o.gates = next::take<float>(work, n * H), o.k = next::take<float>(work, n * s.kv_cols()), o.v = next::take<float>(work, n * s.kv_cols());
        o.half = next::take<uint16_t>(work, n * E), o.norms = next::take<uint16_t>(work, n * H), o.low16 = next::take<uint16_t>(work, n * s.rank);
        return o;
    };
    const uint64_t one = next::measure([&](next::Cursor& work) { (void) lay(work, 64); });
    const int most = (int) (b.region_bytes / one) * 64;
    for (int i = first; i < first + rows; i += most) {
        const int n = std::min(most, first + rows - i);
        next::Cursor work{(uint64_t) b.region};
        const auto o = lay(work, n);
        float *const streams = r.streams() + i * H, *const embedded = b.update;
        r.main().launch<&bk::iq_embed_rows>(e.type, e.rows, e.row_bytes, b.tokens + at.row + i + 1, n, s.width, embedded, kHere, e.first, e.n_first);
        r.main().launch<&pk::rms_rows>(embedded, w.embedding_norm, n, E, E, kEps);
        r.narrow(w.from_embedding, embedded, o.half, n * E);
        r.product(w.from_embedding, o.half, o.side, n);
        r.main().launch<&pk::rms_rows>(streams, w.streams_norm, n, H, H, kEps);
        r.narrow(w.from_streams, streams, o.norms, n * H);
        r.product(w.from_streams, o.norms, o.across, (int64_t) n * kStreams);
        r.main().launch<&bk::add_streams_broadcast>(o.across, o.side, streams, E, kStreams, n);
        r.read(w.layer.mixer_read, streams, n, false, o.norms, o.low, o.low16, o.gates);
        r.product(w.layer.attn.k, r.mixed(w.layer.attn.k), o.k, n);
        r.product(w.layer.attn.v, r.mixed(w.layer.attn.v), o.v, n);
        r.main().launch<&pk::rms_rows>(o.k, w.layer.attn.k_norm, (int64_t) n * kKvHeads, kHeadDim, kHeadDim, kEps);
        r.main().launch<&pk::rope>(o.k, n, kKvHeads, kHeadDim, s.kv_cols(), at.pos + i, c.rope);
        r.keys_in(o.k, o.v, n, at.pos + i, c.state.draft_kv);
    }
    return p;
}

}  // namespace basalt::qwen4exp
