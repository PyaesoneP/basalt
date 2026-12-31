// src/models/mistral5/next/calc/experts_product.hpp - the routed experts' two grouped products over pairs sorted by expert.
#pragma once

#include "basalt/kernels/router.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/next/calc/spec.hpp"

namespace basalt::mistral5 {

/// Sorted pairs: each expert's bounds among them, those bounds in 128-row blocks, and how many pairs there are at most.
struct Group {
    const int32_t *bounds = nullptr, *blocks = nullptr;
    int pairs = 0;
};

/// Pair i's hidden row: row row[i] of `in` through its expert's up half.
inline prefill::mxfp8::Product experts_up(const Spec& s, const unsigned long long* blobs, const Group& g, const void* in,
                                          int64_t in_rows, const int32_t* row, float* hidden) {
    prefill::mxfp8::Product p;
    p.blobs = blobs;
    p.w_rows = s.expert_ff, p.w_cols = s.latent;
    p.n = s.experts;
    p.act = in, p.act_rows = in_rows;
    p.bounds = g.bounds, p.blk_off = g.blocks;
    p.blocks = prefill::mxfp8::max_blocks(g.pairs, s.experts);
    p.ids = row;
    p.dst = hidden, p.ld_dst = s.expert_ff;
    p.w_mxfp4 = true;
    return p;
}

/// The same pairs' hidden rows `mid` through the down half behind it, pair i into row to[i] of `out`.
inline prefill::mxfp8::Product experts_down(const Spec& s, prefill::mxfp8::Product p, const void* mid, int64_t mid_rows,
                                            const int32_t* to, float* out) {
    p.w_off = mxfp4_bytes(s.expert_ff, s.latent);
    p.w_rows = s.latent, p.w_cols = s.expert_ff;
    p.act = mid, p.act_rows = mid_rows;
    p.ids = nullptr;
    p.dst_ids = to;
    p.dst = out, p.ld_dst = s.latent;
    return p;
}

kernels::RouterArgs router_args(const Spec& s);

}  // namespace basalt::mistral5
