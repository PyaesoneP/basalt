// src/models/qwen4exp/next/calc/spec.hpp - a pack's text and tables read into its description.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "models/qwen4exp/next/data/spec.hpp"

namespace basalt::qwen4exp {

/// What a start read of a pack.
struct PackParts {
    const core::Json& meta;
    uint64_t tensors_at = 0;                       ///< the source tensors' section in the file
    const bk::cpu::ExpertLayout& experts;
    std::string draft_index;                       ///< the drafter's tensors, a line each (empty: no drafter)
    uint64_t draft_at = 0;                         ///< their section
    uint64_t draft_experts_at = 0, draft_experts_bytes = 0;
    std::vector<core::Hc8Entry> mixes;             ///< the table of 8-bit hyper-connection matrices
    uint64_t mixes_at = 0;
};
Pack read_pack(const PackParts& parts);

/// The bytes of a [rows][cols] matrix of `type` on the card; 0 for a type no product takes.
uint64_t matrix_bytes(int type, int64_t rows, int64_t cols);

}  // namespace basalt::qwen4exp
