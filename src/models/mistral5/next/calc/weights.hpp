// src/models/mistral5/next/calc/weights.hpp - which tensors a model needs, where each goes and whether the pack has it.
#pragma once

#include "basalt/core/loader.hpp"
#include "models/mistral5/next/data/weights.hpp"
#include "next/data/memory.hpp"

namespace basalt::mistral5 {

/// Lays one tensor after another from `at`, named under a prefix, and lists them.
struct Placer {
    std::vector<Placed>& list;
    next::Cursor& at;
    std::string under;
    bool in_ram = false;

    void* put(const std::string& name, Format f, int64_t rows, int64_t cols) const;
    const float* f32(const std::string& name, int64_t n) const { return (const float*) put(name, Format::F32, 1, n); }
    Mx8 mx8(const std::string& name, int64_t rows, int64_t cols) const {
        return {(const uint8_t*) put(name, Format::Mxfp8, rows, cols), rows, cols};
    }
    Bf16 bf16(const std::string& name, int64_t rows, int64_t cols) const {
        return {(const uint16_t*) put(name, Format::Bf16, rows, cols), rows, cols};
    }
    Ports ports(const std::string& name) const;
};

/// The model's tensors laid out from `card` (and the embedding from `ram`), the drafter's among them when `drafts`.
WeightPlan place_weights(const Pack& p, bool drafts, next::Cursor& card, next::Cursor& ram);

/// The first tensor the pack lacks or holds in another format or shape; empty when it has them all.
std::string missing_weight(const Pack& p, const std::vector<Placed>& tensors);

/// The reads that fill the tensors from the pack, open as `fd`. `start`: they count toward a start's progress.
core::LoadPlan weight_reads(const Pack& p, const std::vector<Placed>& tensors, int fd, int card, bool start);

}  // namespace basalt::mistral5
