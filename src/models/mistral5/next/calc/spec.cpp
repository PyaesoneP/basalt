// src/models/mistral5/next/calc/spec.cpp - see spec.hpp.
#include "models/mistral5/next/calc/spec.hpp"

#include <algorithm>
#include <sstream>

namespace basalt::mistral5 {
namespace {

using core::Json;

/// The blocks of a layer pattern: M a DeltaProduct, * a sparse attention, each with experts when E follows; - a dense MLP.
std::string read_pattern(const std::string& pattern, Spec& s) {
    for (size_t i = 0; i < pattern.size(); ++i) {
        Block b;
        b.name = (int) i;
        switch (pattern[i]) {
        case 'M': b.mixer = Mixer::DeltaProduct, b.state = s.gdp_layers++; break;
        case '*': b.mixer = Mixer::Attention, b.state = s.attn_layers++; break;
        case '-': break;
        default: return "layer pattern: sublayer " + std::to_string(i) + " is '" + pattern[i] + "' (M, *, - or E after a mixer)";
        }
        if (b.mixer != Mixer::None && i + 1 < pattern.size() && pattern[i + 1] == 'E') b.moe = s.moe_layers++, ++i;
        s.blocks.push_back(b);
    }
    return {};
}

/// Whether the kernels run this geometry.
bool runs(const Spec& s, int streams, int gdp_key, int gdp_value) {
    const auto grid = [](int64_t v, int64_t to) { return v > 0 && v % to == 0; };
    const auto within = [](int64_t v, int64_t lo, int64_t hi) { return v >= lo && v <= hi; };
    return streams == kStreams && gdp_key == kGdpK && gdp_value == kGdpV && s.head_dim == kSdsaHeadDim && s.idx_dim == kIdxDim &&
           grid(s.width, 256) && grid(s.ff, 256) && s.vocab > 0 && s.gdp.heads > 0 && within(s.gdp.n, 1, kGdpMaxN) &&
           within(s.gdp.conv, 2, 9) && within(s.heads, 1, kSdsaMaxHeads) && within(s.idx_heads, 1, kIdxMaxHeads) &&
           grid(s.top_k, 128) && grid(s.experts, 32) && s.experts <= 512 && within(s.used, 1, std::min(16, s.experts)) &&
           grid(s.latent, 256) && grid(s.expert_ff, 256) && s.context >= 0 && s.eps > 0 && s.idx_eps > 0 && s.mtp_layers >= 0 &&
           s.mtp_depth >= 0 && s.used * kRows <= kMoePairs && s.expert_layers() <= 256;
}

/// The experts lie layer after layer, every blob one [up | down] pair of MXFP4 matrices.
std::string check_layout(const std::string& text, const Spec& s) {
    std::istringstream in(text);
    std::vector<bool> seen((size_t) s.expert_layers(), false);
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        long long layer = -1, up = 0, down = 0;
        unsigned long long offset = 0, bytes = 0;
        if (!(fields >> layer >> up >> down >> offset >> bytes) || layer < 0 || layer >= s.expert_layers() || seen[(size_t) layer] ||
            up != (int) Format::Mxfp4 || down != (int) Format::Mxfp4 || bytes != s.blob_bytes)
            return "experts.layout: bad line '" + line + "'";
        seen[(size_t) layer] = true;
    }
    const auto missing = std::find(seen.begin(), seen.end(), false);
    return missing == seen.end() ? "" : "experts.layout lists no experts for layer " + std::to_string(missing - seen.begin());
}

/// The numbers of the pack's metadata under the model's name; the first one asked for that it lacks.
struct Numbers {
    const Json& kv;
    std::string missing;

    const Json* find(const std::string& key) {
        const Json* j = kv.get("mistral5." + key);
        if (j == nullptr && missing.empty()) missing = "mistral5." + key;
        return j;
    }
    double at(const std::string& key) {
        const Json* j = find(key);
        return j && j->is_number() ? j->num() : 0.0;
    }
    bool has(const std::string& key) const { return kv.get("mistral5." + key) != nullptr; }
};

void read_sizes(Numbers& n, Spec& s) {
    s.width = (int) n.at("embedding_length");
    s.ff = (int) n.at("feed_forward_length");
    s.vocab = (int) n.at("vocab_size");
    s.context = (int64_t) n.at("context_length");
    s.eps = (float) n.at("attention.layer_norm_rms_epsilon");
    s.max_forget = (float) n.at("residual.max_forget");
    s.heads = (int) n.at("attention.head_count");
    s.head_dim = (int) n.at("attention.key_length");
    s.idx_heads = (int) n.at("attention.indexer.head_count");
    s.idx_dim = (int) n.at("attention.indexer.key_length");
    s.top_k = (int) n.at("attention.indexer.top_k");
    s.idx_eps = (float) n.at("attention.indexer.layer_norm_epsilon");
    s.gdp.heads = (int) n.at("gdp.head_count");
    s.gdp.n = (int) n.at("gdp.householder_count");
    s.gdp.conv = (int) n.at("gdp.conv_kernel");
    s.experts = (int) n.at("expert_count");
    s.used = (int) n.at("expert_used_count");
    s.expert_ff = (int) n.at("expert_feed_forward_length");
    s.latent = (int) n.at("expert_latent_length");
    s.route_scale = (float) n.at("expert_weights_scale");
    s.clamp = (float) n.at("activation_clamp");
    if (n.has("nextn_predict_layers")) s.mtp_layers = (int) n.at("nextn_predict_layers");
    if (n.has("nextn_depth")) s.mtp_depth = (int) n.at("nextn_depth");
}

void read_tower(Numbers& n, Spec::Vision& v) {
    v.layers = (int) n.at("vision.block_count");
    v.width = (int) n.at("vision.embedding_length");
    v.ff = (int) n.at("vision.feed_forward_length");
    v.heads = (int) n.at("vision.head_count");
    v.patch = (int) n.at("vision.patch_size");
    v.image = (int) n.at("vision.image_size");
    v.merge = (int) n.at("vision.spatial_merge_size");
    v.theta = (float) n.at("vision.rope.freq_base");
    v.row_token = (int) n.at("vision.image_token_id");
    v.break_token = (int) n.at("vision.image_break_token_id");
    v.end_token = (int) n.at("vision.image_end_token_id");
}

/// The tensors by name; why one has no place.
std::string read_tensors(const Json& list, uint64_t tensors_at, std::map<std::string, Tensor>& to) {
    for (const auto& [name, j] : list.members) {
        const Json *type = j.get("type_id"), *shape = j.get("shape"), *bytes = j.get("bytes"), *offset = j.get("offset");
        if (!offset) return "tensor " + name + " has no place in the file";
        Tensor& t = to[name];
        t.type = type ? (int) type->num() : 0;
        t.bytes = bytes ? bytes->u64() : 0;
        t.offset = tensors_at + offset->u64();
        if (shape)
            for (const Json& d : shape->items) t.shape.push_back(d.u64());
    }
    return {};
}

}  // namespace

Pack read_pack(const Json& meta, uint64_t tensors_at, const std::string& layout) {
    Pack p;
    Spec& s = p.spec;
    const auto fail = [&](const std::string& why) {
        p.error = why;
        return p;
    };
    const Json *arch = meta.get("arch"), *kv = meta.get("gguf_kv"), *tensors = meta.get("tensors");
    if (!arch || !arch->is_string() || arch->s != "mistral5") return fail("not a mistral5 pack");
    if (!kv || !kv->is_object() || !tensors || !tensors->is_object()) return fail("meta has no gguf_kv / tensors");

    Numbers n{*kv, {}};
    const Json* const pattern = n.find("layer_pattern");
    read_sizes(n, s);
    const int streams = (int) n.at("residual.stream_count"), key = (int) n.at("gdp.key_length"), value = (int) n.at("gdp.value_length");
    if (n.has("vision.block_count")) {
        read_tower(n, s.vision);
        const Spec::Vision& v = s.vision;
        if (v.layers <= 0 || v.width % 256 || v.heads <= 0 || v.width / v.heads != 128 || v.merge != 2)
            return fail("a vision tower this engine does not run");
    }
    if (!n.missing.empty()) return fail("meta.gguf_kv lacks " + n.missing);
    if (const std::string why = read_pattern(pattern->s, s); !why.empty()) return fail(why);
    if (!runs(s, streams, key, value)) return fail("a Mistral 5 geometry this engine does not run");
    s.blob_bytes = mxfp4_bytes(s.expert_ff, s.latent) + mxfp4_bytes(s.latent, s.expert_ff);
    if (const std::string why = read_tensors(*tensors, tensors_at, p.tensors); !why.empty()) return fail(why);
    return fail(check_layout(layout, s));   // (empty: the pack is whole)
}

}  // namespace basalt::mistral5
