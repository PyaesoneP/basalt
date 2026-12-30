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
};

/// The state's buffers in the order a checkpoint has them.
std::vector<Part> parts(const Spec& s, const State& st) {
    const size_t key = (size_t) kIdxDim * sizeof(float);
    std::vector<Part> p = {{st.delta, (size_t) (s.delta_layers * s.delta_floats()) * sizeof(float)},
                           {st.ngram, (size_t) (s.hyper() * kNgramPast) * sizeof(float)}};
    for (const KvCache& k : st.kv) {
        p.push_back({k.tail, (size_t) (attention_shapes(s).idx_block - 1) * key});
        p.push_back({k.dead, key});
        p.push_back({k.block_pos, sizeof(int32_t)});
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

next::Program state_program(const Spec& s, const State& st, uint8_t* host, bool save) {
    next::Program out;
    for (const Part& p : parts(s, st)) {
        if (save) next::on(out, kMain).copy(host, p.at, p.bytes, next::Way::CardToHost);
        else next::on(out, kMain).copy(p.at, host, p.bytes, next::Way::HostToCard);
        host += p.bytes;
    }
    return out;
}

}  // namespace basalt::qwen4exp
