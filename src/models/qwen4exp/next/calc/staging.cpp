// src/models/qwen4exp/next/calc/staging.cpp - see staging.hpp.
#include "models/qwen4exp/next/calc/staging.hpp"

#include "basalt/kernels/exl3_native.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "next/calc/expert_split.hpp"

#include <algorithm>

namespace basalt::qwen4exp {
namespace {

constexpr int64_t kStagedBlobs = 16;   // the staging's size in blobs of the largest layer
constexpr int kWideCode = 10;          // EXL3 codes above it take the CPU several times longer a byte

next::StageRates rates(const bk::cpu::NativeFmt& f) {
    const bool wide = f.exl3 && bk::exl3n::is_type(f.gu_type) && bk::exl3n::code_of(f.gu_type) > kWideCode;
    return {wide ? 7e3 : 45e3, 18e3, 15.0, 35.0};
}

}  // namespace

int staging_slots(const Spec& s) {
    const auto blob = (int64_t) s.max_blob;
    return (int) std::min<int64_t>(bk::kDmStageMax, kStagedBlobs * blob / bk::dec_moe_stage_stride(blob));
}

std::vector<int32_t> staged_shares(const Spec& s) {
    std::vector<int32_t> all;
    for (const bk::cpu::NativeFmt& f : s.expert_fmt) {
        const std::vector<int32_t> layer = next::stage_share(rates(f), (int64_t) f.bytes, bk::kDmCap, staging_slots(s));
        all.insert(all.end(), layer.begin(), layer.end());
    }
    return all;
}

}  // namespace basalt::qwen4exp
