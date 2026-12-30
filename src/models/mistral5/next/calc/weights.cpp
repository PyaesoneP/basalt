// src/models/mistral5/next/calc/weights.cpp - see weights.hpp.
#include "models/mistral5/next/calc/weights.hpp"

#include "models/mistral5/next/calc/spec.hpp"
#include "next/calc/memory.hpp"

namespace basalt::mistral5 {
namespace {

uint64_t bytes_of(Format f, int64_t rows, int64_t cols) {
    switch (f) {
    case Format::F32: return (uint64_t) (rows * cols) * 4;
    case Format::Bf16: return (uint64_t) (rows * cols) * 2;
    case Format::Mxfp4: return mxfp4_bytes(rows, cols);
    case Format::Mxfp8: return mxfp8_bytes(rows, cols);
    }
    return 0;
}

/// Lays one tensor after another under a name prefix.
struct Placer {
    std::vector<Placed>& list;
    next::Cursor& at;
    std::string under;
    bool in_ram = false;

    void* put(const std::string& name, Format f, int64_t rows, int64_t cols) const {
        void* to = next::take<uint8_t>(at, (int64_t) bytes_of(f, rows, cols));
        list.push_back({under + name, f, rows, cols, to, in_ram});
        return to;
    }
    const float* f32(const std::string& name, int64_t n) const { return (const float*) put(name, Format::F32, 1, n); }
    Mx8 mx8(const std::string& name, int64_t rows, int64_t cols) const {
        return {(const uint8_t*) put(name, Format::Mxfp8, rows, cols), rows, cols};
    }
    Bf16 bf16(const std::string& name, int64_t rows, int64_t cols) const {
        return {(const uint16_t*) put(name, Format::Bf16, rows, cols), rows, cols};
    }
    Ports ports(const std::string& name) const {
        return {f32(name + "_read", kStreams), f32(name + "_write", kStreams), f32(name + "_retain", kStreams)};
    }
};

AttentionWeights attention(const Placer& p, const Spec& s) {
    const int64_t E = s.width;
    AttentionWeights a;
    a.qkv = p.mx8("attn_qkv", s.q_cols() + 2 * s.head_dim, E);
    a.out = p.mx8("attn_out", E, s.q_cols());
    a.idx_q = p.mx8("idx_q", (int64_t) s.idx_heads * s.idx_dim, E);
    a.idx_kw = p.bf16("idx_kw", (int64_t) next::round_up((uint64_t) (s.idx_dim + s.idx_heads), 16), E);
    a.q_norm = p.f32("idx_q_norm", E), a.q_bias = p.f32("idx_q_norm_b", E);
    a.k_norm = p.f32("idx_k_norm", s.idx_dim), a.k_bias = p.f32("idx_k_norm_b", s.idx_dim);
    return a;
}

DeltaProductWeights delta_product(const Placer& p, const Spec& s) {
    DeltaProductWeights d;
    d.in = p.bf16("gdp_in", s.gdp.conv_cols() + s.gdp.out_cols(), s.width);
    d.out = p.bf16("gdp_out", s.width, s.gdp.out_cols());
    d.betas = p.bf16("gdp_ab", s.gdp_betas(), s.width);
    d.conv = p.f32("gdp_conv", (int64_t) s.gdp.conv_cols() * s.gdp.conv);
    d.a_log = p.f32("gdp_a_log", s.gdp.heads), d.dt_bias = p.f32("gdp_dt_bias", s.gdp.heads);
    d.norm = p.f32("gdp_norm", s.gdp.out_cols());
    return d;
}

ExpertWeights experts(const Placer& p, const Pack& pack, int layer) {
    const Spec& s = pack.spec;
    const auto up = pack.tensors.find(p.under + "shexp_up");
    const int64_t shared = up != pack.tensors.end() && up->second.shape.size() == 2 ? (int64_t) up->second.shape[1] : 0;
    ExpertWeights m;
    m.layer = layer;
    m.norm = p.f32("moe_norm", s.width), m.bias = p.f32("moe_router_bias", s.experts);
    m.latent_norm = p.f32("moe_lat_norm", s.latent);
    m.router = p.bf16("moe_router", s.experts, s.width);
    m.down = p.bf16("moe_lat_down", s.latent, s.width), m.up = p.bf16("moe_lat_up", s.width, s.latent);
    m.shared_up = p.mx8("shexp_up", shared, s.width), m.shared_down = p.mx8("shexp_down", s.width, shared);
    return m;
}

BlockWeights block(const Placer& p, const Pack& pack, const Block& b) {
    const Spec& s = pack.spec;
    BlockWeights w;
    w.block = b;
    if (b.mixer == Mixer::None) {
        w.ff_norm = p.f32("ffn_norm", s.width), w.ff = p.ports("ffn");
        w.up = p.mx8("ffn_up", s.ff, s.width), w.down = p.mx8("ffn_down", s.width, s.ff);
        return w;
    }
    w.mixer_norm = p.f32("attn_norm", s.width), w.mixer = p.ports("attn");
    if (b.mixer == Mixer::DeltaProduct) w.gdp = delta_product(p, s);
    else w.attn = attention(p, s);
    if (b.moe >= 0) {
        w.ff_norm = p.f32("ffn_norm", s.width), w.ff = p.ports("ffn");
        w.moe = experts(p, pack, b.moe);
        w.moe.read = p.f32("moe_read", kStreams);
    }
    return w;
}

}  // namespace

WeightPlan place_weights(const Pack& pack, bool drafts, next::Cursor& card, next::Cursor& ram) {
    const Spec& s = pack.spec;
    WeightPlan plan;
    Weights& w = plan.at;
    w.embedding = Placer{plan.tensors, ram, "", true}.bf16("token_embd", s.vocab, s.width).w;
    const Placer top{plan.tensors, card, ""};
    w.head = top.bf16("output", s.vocab, s.width);
    w.final_norm = top.f32("output_norm", s.width), w.readout = top.f32("readout", kStreams);
    for (const Block& b : s.blocks)
        w.blocks.push_back(block({plan.tensors, card, "blk." + std::to_string(b.name) + "."}, pack, b));
    if (drafts) {
        const Placer p{plan.tensors, card, "mtp."};
        DraftWeights& d = w.draft;
        d.embed_norm = p.f32("enorm", s.width), d.state_norm = p.f32("hnorm", s.width), d.norm = p.f32("norm", s.width);
        d.mixer_norm = p.f32("attn_norm", s.width), d.ff_norm = p.f32("ffn_norm", s.width);
        d.in = p.mx8("eh_proj", s.width, 2 * (int64_t) s.width);
        d.attn = attention(p, s);
        d.moe = experts(p, pack, s.moe_layers);
    }
    return plan;
}

std::string missing_weight(const Pack& pack, const std::vector<Placed>& tensors) {
    for (const Placed& t : tensors) {
        const auto it = pack.tensors.find(t.name);
        if (it == pack.tensors.end()) return t.name + " is missing";
        const bool whole = t.format != Format::Mxfp8 || (t.rows > 0 && t.rows % 128 == 0 && t.cols % 128 == 0);
        if (it->second.type != (int) t.format || !whole || it->second.bytes != bytes_of(t.format, t.rows, t.cols))
            return t.name + " is not type " + std::to_string((int) t.format) + " [" + std::to_string(t.rows) + "][" +
                   std::to_string(t.cols) + "]";
    }
    return {};
}

core::LoadPlan weight_reads(const Pack& pack, const std::vector<Placed>& tensors, int fd, int card, bool start) {
    core::LoadPlan reads;
    const int file = reads.file_fd(fd);
    for (const Placed& t : tensors) {
        const Tensor& from = pack.tensors.at(t.name);
        core::LoadItem item;
        item.file = file;
        item.off = from.offset;
        item.bytes = from.bytes;
        if (t.in_ram) item.host = (uint8_t*) t.to;
        else item.dev = t.to;
        item.device = card;
        if (!start) item.count = 0;
        reads.add(item);
    }
    return reads;
}

}  // namespace basalt::mistral5
