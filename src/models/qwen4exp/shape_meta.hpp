// src/models/qwen4exp/shape_meta.hpp - the family's architecture ids, and which built shape a pack's widths make.
#pragma once

#include "basalt/models/qwen4exp/shape.hpp"

#include <cstdint>
#include <iterator>
#include <string>

namespace basalt::models::qwen4exp {

/// The architecture ids of the family's packs: Flash-Next's, and the Qwen4-35B-A3B pack's (its converter names it
/// qwen4moe).  A pack's keys sit under its own id.
inline constexpr const char* kArchIds[] = {"qwen4exp", "qwen4moe"};

/// The pack's architecture id when it is one of kArchIds, else "".
template <class Meta>   // a GgufFile, a pack's gguf_kv (core::Json), or anything whose get(key) has .s and .u
inline std::string meta_arch(const Meta& g) {
    const auto* a = g.get("general.architecture");
    if (!a) return {};
    for (const char* id : kArchIds)
        if (a->s == id) return a->s;
    return {};
}

/// The value of `<arch>.<key>`, or null.
template <class Meta>
inline const auto* meta_get(const Meta& g, const std::string& arch, const char* key) {
    return g.get(arch + "." + key);
}

/// The index of the shape a pack's widths make, or -1 with `why` naming the widths.  The expert count may be below the
/// shape's (a pruned pack); every other width is the shape's.
template <class Meta>
inline int shape_of_meta(const Meta& g, std::string& why) {
    const std::string arch = meta_arch(g);
    if (arch.empty()) {
        why = "not a qwen4exp-family pack";
        return -1;
    }
    struct Want { const char* key; int Shape::*field; bool at_most; };
    static constexpr Want kWant[] = {
        {"block_count", &Shape::layers, false},            {"embedding_length", &Shape::embd, false},
        {"attention.head_count", &Shape::heads, false},    {"ssm.time_step_rank", &Shape::gdn_v, false},
        {"expert_feed_forward_length", &Shape::ff, false}, {"hyper_connection.low_rank", &Shape::lr, false},
        {"expert_used_count", &Shape::k, false},           {"expert_count", &Shape::ne, true},
    };
    std::string have;
    int64_t v[std::size(kWant)];
    for (size_t i = 0; i < std::size(kWant); ++i) {
        const auto* m = meta_get(g, arch, kWant[i].key);
        if (!m) {
            why = "missing " + arch + "." + kWant[i].key;
            return -1;
        }
        v[i] = (int64_t) m->u;
        have += std::string(have.empty() ? "" : ", ") + kWant[i].key + " " + std::to_string(v[i]);
    }
    for (int s = 0; s < kShapeCount; ++s) {
        bool ok = true;
        for (size_t i = 0; i < std::size(kWant) && ok; ++i) {
            const int64_t w = kShapes[s].*kWant[i].field;
            ok = kWant[i].at_most ? v[i] >= 1 && v[i] <= w : v[i] == w;
        }
        if (ok) return s;
    }
    why = "the widths (" + have + ") are none of the built shapes (shape.hpp)";
    return -1;
}

}  // namespace basalt::models::qwen4exp
