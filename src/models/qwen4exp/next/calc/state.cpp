// src/models/qwen4exp/next/calc/state.cpp - see state.hpp.
#include "models/qwen4exp/next/calc/state.hpp"

#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/calc/program.hpp"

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

}  // namespace basalt::qwen4exp
