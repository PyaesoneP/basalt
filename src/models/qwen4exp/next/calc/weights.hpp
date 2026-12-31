// src/models/qwen4exp/next/calc/weights.hpp - which tensors the model needs, where each goes and the reads that fill them.
#pragma once

#include "basalt/core/loader.hpp"
#include "models/qwen4exp/next/data/weights.hpp"
#include "next/data/memory.hpp"

namespace basalt::qwen4exp {

constexpr int64_t kFirstRows = 8192;   ///< rows of the embedding on the card, the most used of the vocabulary

/// The model's tensors laid out from `card` (and the embedding from `ram`), the drafter's among them when `drafts`. An error
/// names the first tensor the pack lacks or holds in a form its reader does not take.
WeightPlan place_weights(const Pack& p, bool drafts, next::Cursor& card, next::Cursor& ram);

/// The vectors the readers take as F32 and the pack holds in 16 bits, gathered in one block of RAM on their way to the card.
struct Widened {
    const Placed* tensor = nullptr;
    int type = 0;
    int64_t n = 0;
    uint64_t in = 0, out = 0;   ///< bytes from the start of the 16-bit values and of the F32 ones
};
struct WidenPlan {
    std::vector<Widened> vectors;
    uint64_t in_bytes = 0, out_bytes = 0;
};
WidenPlan plan_widening(const Pack& p, const std::vector<Placed>& tensors);
/// One of them: 1 + w for a normalization's gain, -exp(w) for a decay's logarithm.
void widen(Widen how, int type, const uint16_t* in, int64_t n, float* out);

/// The reads that fill the tensors from the pack, open as `fd`; the widened vectors' values land in `values`.
core::LoadPlan weight_reads(const Pack& p, const WeightPlan& plan, const WidenPlan& widened, uint8_t* values, int fd, int card);

}  // namespace basalt::qwen4exp
