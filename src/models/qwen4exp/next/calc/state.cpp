// src/models/qwen4exp/next/calc/state.cpp - see state.hpp.
#include "models/qwen4exp/next/calc/state.hpp"

#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/program.hpp"

#include <format>
#include <vector>

namespace basalt::qwen4exp {
namespace {

struct Part {
    void* at;
    size_t bytes;
    int layer;   ///< the one that leaves it
};

/// The state's buffers in the order a checkpoint has them.
std::vector<Part> parts(const Spec& s, const State& st) {
    const size_t key = (size_t) kIdxDim * sizeof(float), delta = (size_t) s.delta_floats() * sizeof(float);
    std::vector<int> deltas, attentions;
    int ngram = 0;
    for (int l = 0; l < (int) s.layers.size(); ++l) {
        (s.layers[(size_t) l].mixer == Mixer::DeltaNet ? deltas : attentions).push_back(l);
        if (s.layers[(size_t) l].ngram) ngram = l;
    }
    std::vector<Part> p;
    for (size_t i = 0; i < deltas.size(); ++i) p.push_back({st.delta + (int64_t) i * s.delta_floats(), delta, deltas[i]});
    p.push_back({st.ngram, (size_t) (s.hyper() * kNgramPast) * sizeof(float), ngram});
    for (size_t i = 0; i < st.kv.size(); ++i) {
        const KvCache& k = st.kv[i];
        p.push_back({k.tail, (size_t) (attention_shapes(s).idx_block - 1) * key, attentions[i]});
        p.push_back({k.dead, key, attentions[i]});
        p.push_back({k.block_pos, sizeof(int32_t), attentions[i]});
    }
    return p;
}

}  // namespace

size_t state_bytes(const Spec& s) {
    State none;
    none.kv.resize((size_t) s.attn_layers);
    size_t bytes = sizeof(Past);
    for (const Part& p : parts(s, none)) bytes += p.bytes;
    return bytes;
}

next::Program state_program(const Spec& s, const State& st, uint8_t* host, bool save, int layer) {
    next::Program out;
    for (const Part& p : parts(s, st)) {
        const bool asked = layer < 0 || layer == p.layer;
        if (asked && save) next::on(out, kMain).copy(host, p.at, p.bytes, next::Way::CardToHost);
        if (asked && !save) next::on(out, kMain).copy(p.at, host, p.bytes, next::Way::HostToCard);
        host += p.bytes;
    }
    return out;
}

std::vector<next::CacheRows> rows_of(const Spec& s, const Settings& set, const State& st, int64_t pos) {
    const bk::QsaShapes a = attention_shapes(s);
    next::CacheRows shape{(int) set.kv, (int64_t) next::round_up((uint64_t) pos, (uint64_t) a.page_size), a.page_size, a.n_head_kv, a.head_dim};
    const auto values = (uint64_t) (shape.rows * a.n_head_kv * a.head_dim);
    const auto rows = [&](const KvCache& k) {
        next::CacheRows r = shape;
        if (set.kv == KvFmt::Int8) {
            r.keys = {(uint8_t*) k.k_codes, values}, r.values = {(uint8_t*) k.v_codes, values};
            r.key_scales = {(uint8_t*) k.k_scales, values / bk::KV_Q8_GROUP * 2}, r.value_scales = {(uint8_t*) k.v_scales, values / bk::KV_Q8_GROUP * 2};
        } else {
            r.keys = {(uint8_t*) k.k, values * 2}, r.values = {(uint8_t*) k.v, values * 2};
        }
        if (k.pooled == nullptr) return r;
        r.index_rows = pos / a.idx_block + 1, r.index_dim = kIdxDim;
        r.index = {(uint8_t*) k.pooled, (uint64_t) (r.index_rows * kIdxDim) * 4};
        return r;
    };
    std::vector<next::CacheRows> out;
    for (const KvCache& k : st.kv) out.push_back(rows(k));
    if (set.drafts > 0) out.push_back(rows(st.draft_kv));
    return out;
}

std::string state_form(const Settings& set) {
    const bk::RopeScaling& r = set.rope;
    return std::format("kv {} drafts {} rope {} {} {} {} {} {} {} {} {}", (int) set.kv, set.drafts > 0, (int) r.type, r.freq_base, r.factor, r.freq_scale_in,
                       r.orig_ctx, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow);
}

}  // namespace basalt::qwen4exp
