// src/models/mistral5/next/calc/spec.hpp - a pack's metadata read as a Spec and a tensor table.
#pragma once

#include "models/mistral5/next/data/spec.hpp"

#include "basalt/core/model_file.hpp"

namespace basalt::mistral5 {

/// `meta`: the pack's meta section; `tensors_at`: where its tensor section starts in the file; `layout`: its expert
/// layout's text.
Pack read_pack(const core::Json& meta, uint64_t tensors_at, const std::string& layout);

/// An MXFP8 matrix's bytes: per 128 values four scales and 128 codes.
constexpr uint64_t mxfp8_bytes(int64_t rows, int64_t cols) { return (uint64_t) rows * (uint64_t) (cols / 128) * 132; }
/// An MXFP4 matrix's bytes: per 32 values a scale and 16 bytes of code pairs.
constexpr uint64_t mxfp4_bytes(int64_t rows, int64_t cols) { return (uint64_t) rows * (uint64_t) (cols / 32) * 17; }

}  // namespace basalt::mistral5
