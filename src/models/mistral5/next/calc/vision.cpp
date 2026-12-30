// src/models/mistral5/next/calc/vision.cpp - see vision.hpp.
#include "models/mistral5/next/calc/vision.hpp"

#include "basalt/kernels/blas.hpp"
#include "models/mistral5/next/calc/weights.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/program.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::mistral5 {
using next::on;
using next::Program;
using next::take;

namespace {

constexpr float kEps = 1e-5f;    // the tower's norms
constexpr int kChunk = 512;      // rows of a product with wide results
constexpr int kQueries = 64;     // rows of an attention step, all heads at once
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f}, kDeviation[3] = {0.26862954f, 0.26130258f, 0.27577711f};

int64_t patch_values(const Spec::Vision& v) { return 3ll * v.patch * v.patch; }

/// out [n][m.rows] = rows [n][m.cols] . m^T, added to what `out` has when `add`.
kernels::Gemm product(void* blas, const Bf16& m, const uint16_t* rows, int n, float* out, bool add = false) {
    kernels::Gemm g;
    g.blas = blas, g.ta = true;
    g.m = (int) m.rows, g.n = n, g.k = (int) m.cols;
    g.a = m.w, g.lda = (int) m.cols;
    g.b = rows, g.ldb = (int) m.cols;
    g.c = out, g.ldc = (int) m.rows;
    g.beta = add ? 1.f : 0.f;
    return g;
}

/// The scores of rows [at, at + n) as queries, their softmax and the values it weighs, into w.normed.
void attend(Program& p, const Spec::Vision& v, const TowerWork& w, int patches, int at, int n, void* blas) {
    const int size = v.width / v.heads, W = v.width;
    kernels::Gemm s;   // a head: scores^T [patches][n] = K . Q^T, scaled
    s.blas = blas, s.ta = true;
    s.m = patches, s.n = n, s.k = size;
    s.alpha = 1.f / std::sqrt((float) size);
    s.a = w.k, s.b = w.q + (int64_t) at * W, s.c = w.scores;
    s.lda = W, s.ldb = W, s.ldc = patches;
    s.batch = v.heads, s.sa = size, s.sb = size, s.sc = (int64_t) patches * n;
    on(p).launch<&kernels::gemm>(s);
    on(p).launch<&v_softmax_bf16>(w.scores, (int64_t) v.heads * n, patches, w.chances);
    kernels::Gemm o;   // a head: out^T [size][n] = V^T . P^T, into the rows' columns of the head
    o.blas = blas;
    o.m = size, o.n = n, o.k = patches;
    o.a = w.v, o.b = w.chances, o.c = w.normed + (int64_t) at * W;
    o.lda = W, o.ldb = patches, o.ldc = W, o.c_bf16 = true;
    o.batch = v.heads, o.sa = size, o.sb = (int64_t) patches * n, o.sc = size;
    on(p).launch<&kernels::gemm>(o);
}

}  // namespace

TowerLayer place_layer(const Spec& s, int layer, next::Cursor& at, std::vector<Placed>& list) {
    const int64_t W = s.vision.width, F = s.vision.ff;
    const Placer p{list, at, "v.blk." + std::to_string(layer) + "."};
    TowerLayer t;
    t.attn_norm = p.f32("attn_norm", W), t.ff_norm = p.f32("ffn_norm", W);
    t.qkv = p.bf16("attn_qkv", 3 * W, W), t.out = p.bf16("attn_out", W, W);
    t.gate_up = p.bf16("ffn_gate_up", 2 * F, W), t.down = p.bf16("ffn_down", W, F);
    return t;
}

TowerEnds place_ends(const Spec& s, next::Cursor& at, std::vector<Placed>& list) {
    const int64_t W = s.vision.width, E = s.width;
    const Placer p{list, at, "v."};
    TowerEnds t;
    t.patch = p.bf16("patch_embd", W, patch_values(s.vision));
    t.first_norm = p.f32("ln_pre", W), t.last_norm = p.f32("pre_proj_norm", W);
    t.merger = p.bf16("merger", W, 4 * W);
    t.adapter_in = p.bf16("adapter_in", E, W), t.adapter_out = p.bf16("adapter_out", E, E);
    return t;
}

std::vector<Placed> tower_tensors(const Spec& s) {
    std::vector<Placed> list;
    next::Cursor none;
    for (int l = 0; l < s.vision.layers; ++l) (void) place_layer(s, l, none, list);
    (void) place_ends(s, none, list);
    return list;
}

PatchGrid patch_grid(const Spec::Vision& v, int w, int h) {
    const double over = std::max((double) h, (double) w) / (double) v.image;
    double wide = w, high = h;
    if (over > 1) wide = std::nearbyint((double) w / over), high = std::nearbyint((double) h / over);   // halves to even
    const int token = v.patch * v.merge;
    return {(((int) wide - 1) / token + 1) * v.merge, (((int) high - 1) / token + 1) * v.merge};
}

TowerWork lay_tower(const Spec& s, const PatchGrid& g, next::Cursor& at) {
    const int64_t N = g.patches(), W = s.vision.width, F = s.vision.ff, E = s.width, M = N / 4, P = patch_values(s.vision);
    std::vector<Placed> none;
    TowerWork w;
    for (TowerLayer& l : w.layer) l = place_layer(s, 0, at, none);
    w.ends = place_ends(s, at, none);
    w.rows = take<float>(at, N * W);
    for (uint16_t** b : {&w.normed, &w.q, &w.k, &w.v}) *b = take<uint16_t>(at, N * W);
    w.product = take<float>(at, kChunk * std::max(2 * F, 3 * W));
    w.gated = take<uint16_t>(at, kChunk * F);
    next::Cursor first = at, scores = at, last = at;
    w.planar = take<float>(first, N * P), w.patch_rows = take<float>(first, N * P), w.patch_in = take<uint16_t>(first, N * P);
    w.scores = take<float>(scores, (int64_t) s.vision.heads * kQueries * N);
    w.chances = take<uint16_t>(scores, (int64_t) s.vision.heads * kQueries * N);
    w.merged = take<float>(last, M * std::max(E, W)), w.merged_in = take<uint16_t>(last, M * std::max(E, W));
    w.out = take<float>(last, M * E);
    at.at = std::max({first.at, scores.at, last.at});
    return w;
}

std::vector<float> planes_of(const vision::Image& picture) {
    const size_t pixels = (size_t) picture.w * (size_t) picture.h;
    std::vector<float> out(3 * pixels);
    for (size_t i = 0; i < pixels; ++i)
        for (size_t c = 0; c < 3; ++c) out[c * pixels + i] = ((float) picture.rgb[i * 3 + c] / 255.0f - kMean[c]) / kDeviation[c];
    return out;
}

Program first_program(const Spec& s, const TowerWork& w, const PatchGrid& g, void* blas) {
    const int N = g.patches(), W = s.vision.width;
    const int64_t values = N * patch_values(s.vision);
    Program p;
    on(p).launch<&v_patches>(w.planar, g.x, g.y, s.vision.patch, w.patch_rows);
    on(p).launch<&round_bf16_pack>(w.patch_rows, w.patch_in, values);
    on(p).launch<&kernels::gemm>(product(blas, w.ends.patch, w.patch_in, N, w.rows));
    on(p).launch<&v_rms_bf16>(w.rows, w.ends.first_norm, N, W, kEps, w.normed);
    on(p).launch<&v_bf16_to_f32>(w.normed, (int64_t) N * W, w.rows);
    return p;
}

Program layer_program(const Spec& s, const TowerWork& w, const PatchGrid& g, int place, void* blas) {
    const Spec::Vision& v = s.vision;
    const TowerLayer& t = w.layer[place];
    const int N = g.patches(), W = v.width;
    Program p;
    on(p).launch<&v_rms_bf16>(w.rows, t.attn_norm, N, W, kEps, w.normed);
    for (int at = 0; at < N; at += kChunk) {
        const int n = std::min(kChunk, N - at);
        const int64_t row = (int64_t) at * W;
        on(p).launch<&kernels::gemm>(product(blas, t.qkv, w.normed + row, n, w.product));
        on(p).launch<&v_qkv_rope>(w.product, n, at, g.x, v.heads, W / v.heads, v.theta, w.q + row, w.k + row, w.v + row);
    }
    for (int at = 0; at < N; at += kQueries) attend(p, v, w, N, at, std::min(kQueries, N - at), blas);
    on(p).launch<&kernels::gemm>(product(blas, t.out, w.normed, N, w.rows, true));
    on(p).launch<&v_rms_bf16>(w.rows, t.ff_norm, N, W, kEps, w.normed);
    for (int at = 0; at < N; at += kChunk) {
        const int n = std::min(kChunk, N - at);
        const int64_t row = (int64_t) at * W;
        on(p).launch<&kernels::gemm>(product(blas, t.gate_up, w.normed + row, n, w.product));
        on(p).launch<&v_swiglu>(w.product, n, v.ff, w.gated);
        on(p).launch<&kernels::gemm>(product(blas, t.down, w.gated, n, w.rows + row, true));
    }
    return p;
}

Program last_program(const Spec& s, const TowerWork& w, const PatchGrid& g, void* blas) {
    const int N = g.patches(), M = N / 4, W = s.vision.width;
    Program p;
    on(p).launch<&v_rms_bf16>(w.rows, w.ends.last_norm, N, W, kEps, w.normed);
    on(p).launch<&v_unfold2>(w.normed, g.x, g.y, W, w.q);   // [M][4 W], in the queries' memory
    on(p).launch<&kernels::gemm>(product(blas, w.ends.merger, w.q, M, w.merged));
    on(p).launch<&round_bf16_pack>(w.merged, w.merged_in, (int64_t) M * W);
    on(p).launch<&kernels::gemm>(product(blas, w.ends.adapter_in, w.merged_in, M, w.merged));
    on(p).launch<&v_gelu_bf16>(w.merged, (int64_t) M * s.width, w.merged_in);
    on(p).launch<&kernels::gemm>(product(blas, w.ends.adapter_out, w.merged_in, M, w.out));
    return p;
}

next::Picture with_breaks(const std::vector<float>& rows, const PatchGrid& g, const std::vector<float>& line_end,
                          const std::vector<float>& end) {
    const int across = g.x / 2, down = g.y / 2;
    const size_t line = (size_t) across * line_end.size();
    next::Picture out;
    out.nx = across + 1, out.ny = down;
    out.rows.reserve((line + line_end.size()) * (size_t) down);
    for (int y = 0; y < down; ++y) {
        const auto from = rows.begin() + (std::ptrdiff_t) ((size_t) y * line);
        const std::vector<float>& mark = y + 1 < down ? line_end : end;
        out.rows.insert(out.rows.end(), from, from + (std::ptrdiff_t) line);
        out.rows.insert(out.rows.end(), mark.begin(), mark.end());
    }
    return out;
}

void over_white(vision::Image& picture, const std::vector<uint8_t>& alpha) {
    for (size_t i = 0; i < alpha.size(); ++i)
        for (size_t c = 0; c < 3; ++c) {
            uint8_t& v = picture.rgb[i * 3 + c];
            v = (uint8_t) ((v * alpha[i] + 255 * (255 - alpha[i]) + 127) / 255);
        }
}

}  // namespace basalt::mistral5
