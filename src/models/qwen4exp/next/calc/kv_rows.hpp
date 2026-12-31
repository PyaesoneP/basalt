// src/models/qwen4exp/next/calc/kv_rows.hpp - a cache's rows of keys and values in each of their formats.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "models/qwen4exp/next/data/buffers.hpp"

namespace basalt::qwen4exp {

/// Held rotated by the Hadamard matrix, which spreads a head's outliers over its 4-bit codes.
constexpr bool rotated(RowFmt f) { return f == RowFmt::Q4_0 || f == RowFmt::Nvfp4; }

/// Bytes of a head's row at one position, its scales apart.
inline uint64_t row_bytes(RowFmt f) {
    if (rotated(f)) return bk::kv_q4_bytes_per_head(kHeadDim);
    return (uint64_t) kHeadDim * (f == RowFmt::Int8 ? 1 : 2);
}
constexpr uint64_t scale_bytes(RowFmt f) { return f == RowFmt::Int8 ? kHeadDim / bk::KV_Q8_GROUP * 2 : 0; }

/// The drafter's rows are both of one format.
constexpr KvForm draft_form(KvForm f) { return {f.keys, f.keys}; }

inline uint16_t* halves(const KvRows& r) { return r.fmt == RowFmt::Fp16 ? reinterpret_cast<uint16_t*>(r.at) : nullptr; }
inline int8_t* codes(const KvRows& r) { return r.fmt == RowFmt::Int8 ? reinterpret_cast<int8_t*>(r.at) : nullptr; }
inline uint8_t* packed(const KvRows& r) { return rotated(r.fmt) ? r.at : nullptr; }

/// Keys and values as a kernel's arguments name them.
template <class Args>
void name_rows(Args& a, const KvRows& keys, const KvRows& values) {
    a.k_pool = halves(keys), a.v_pool = halves(values);
    a.k_q = codes(keys), a.v_q = codes(values), a.k_scale = keys.scales, a.v_scale = values.scales;
    a.k_q4 = packed(keys), a.v_q4 = packed(values), a.kv_fp4 = values.fmt == RowFmt::Nvfp4;
}

}  // namespace basalt::qwen4exp
