// tests/models/mistral5/next/tiny.hpp - a small Mistral 5 pack's metadata and tensor table, for the tests of the pure code.
#pragma once

#include "models/mistral5/next/calc/spec.hpp"
#include "models/mistral5/next/calc/weights.hpp"

#include <map>
#include <string>

namespace basalt::mistral5::tiny {

/// The pack's keys as text; a test changes or removes some.
inline std::map<std::string, std::string> keys() {
    return {{"layer_pattern", "\"MEM*E-\""}, {"embedding_length", "512"}, {"feed_forward_length", "768"}, {"vocab_size", "1000"},
            {"context_length", "1048576"}, {"attention.layer_norm_rms_epsilon", "1e-5"}, {"residual.max_forget", "0.5"},
            {"attention.head_count", "4"}, {"attention.key_length", std::to_string(kSdsaHeadDim)},
            {"attention.indexer.head_count", "2"}, {"attention.indexer.key_length", std::to_string(kIdxDim)},
            {"attention.indexer.top_k", "128"}, {"attention.indexer.layer_norm_epsilon", "1e-6"}, {"gdp.head_count", "4"},
            {"gdp.householder_count", "2"}, {"gdp.conv_kernel", "4"}, {"expert_count", "64"}, {"expert_used_count", "4"},
            {"expert_feed_forward_length", "512"}, {"expert_latent_length", "256"}, {"expert_weights_scale", "2.5"},
            {"activation_clamp", "20"}, {"nextn_predict_layers", "1"}, {"nextn_depth", "3"},
            {"residual.stream_count", std::to_string(kStreams)}, {"gdp.key_length", std::to_string(kGdpK)},
            {"gdp.value_length", std::to_string(kGdpV)}};
}

inline std::string layout(int layers, uint64_t blob, int type = (int) Format::Mxfp4) {
    std::string t = "# layer up down offset bytes\n";
    for (int l = 0; l < layers; ++l)
        t += std::to_string(l) + " " + std::to_string(type) + " " + std::to_string(type) + " " + std::to_string(l * 64 * blob) + " " +
             std::to_string(blob) + "\n";
    return t;
}

inline uint64_t blob() { return mxfp4_bytes(512, 256) + mxfp4_bytes(256, 512); }

inline Pack read(const std::map<std::string, std::string>& kv, const std::string& layout_text, const std::string& tensors = "") {
    std::string text = R"({"arch":"mistral5","gguf_kv":{)";
    for (const auto& [k, v] : kv) text += "\"mistral5." + k + "\":" + v + ",";
    text.back() = '}';
    text += ",\"tensors\":{" + tensors + "}}";
    core::Json meta;
    std::string err;
    if (!core::parse_json(text.data(), text.size(), meta, err)) return {{}, {}, "json: " + err};
    return read_pack(meta, 4096, layout_text);
}

/// The pack with every tensor its model needs (the shared experts 256 wide), one after another in the file.
inline Pack whole() {
    Pack p = read(keys(), layout(3, blob()));
    for (const char* at : {"blk.0.", "blk.3.", "mtp."}) p.tensors[std::string(at) + "shexp_up"] = {(int) Format::Mxfp8, {512, 256}, 0, 0};
    next::Cursor card, ram;
    uint64_t offset = 4096;
    for (const Placed& t : place_weights(p, true, card, ram).tensors) {
        const uint64_t n = (uint64_t) (t.rows * t.cols);
        const uint64_t bytes = t.format == Format::F32 ? n * 4 : t.format == Format::Bf16 ? n * 2 : mxfp8_bytes(t.rows, t.cols);
        p.tensors[t.name] = {(int) t.format, {(uint64_t) t.cols, (uint64_t) t.rows}, offset, bytes};
        offset += bytes;
    }
    return p;
}

}  // namespace basalt::mistral5::tiny
