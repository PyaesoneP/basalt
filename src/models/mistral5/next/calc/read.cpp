// src/models/mistral5/next/calc/read.cpp - see read.hpp.
#include "models/mistral5/next/calc/read.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "models/mistral5/next/calc/experts_product.hpp"

#include <algorithm>

namespace basalt::mistral5 {

namespace bk = basalt::kernels;
namespace mxp = basalt::prefill::mxfp8;
using next::on;
using next::Program;
using next::Way;

std::vector<ReadGroup> plan_read(int64_t pos, int64_t n, const std::vector<int64_t>& stops, int rows, int chunks) {
    std::vector<ReadGroup> groups;
    size_t stop = 0;
    for (int64_t at = pos, end = pos + n; at < end;) {
        if (groups.empty() || (int) groups.back().chunks.size() == chunks) groups.push_back({at, 0, {}});
        ReadGroup& g = groups.back();
        while (stop < stops.size() && stops[stop] <= at) ++stop;
        const bool cut = stop < stops.size() && stops[stop] <= std::min(at + rows, end);
        const int64_t to = cut ? stops[stop] : std::min(at + rows, end);
        g.chunks.push_back({g.rows, (int) (to - at), cut ? (int) stop : -1});
        g.rows += to - at;
        at = to;
    }
    return groups;
}

int64_t read_ram_rows(const std::vector<ReadGroup>& groups, int rows) {
    size_t most = 0;
    for (const ReadGroup& g : groups) most = std::max(most, g.chunks.size());
    return (int64_t) most * rows;
}

std::vector<int32_t> group_inputs(const int32_t* tokens, const ReadGroup& g, int rows) {
    std::vector<int32_t> in(g.chunks.size() * (size_t) io_stride(rows), 0);
    for (size_t i = 0; i < g.chunks.size(); ++i) {
        const Chunk& ch = g.chunks[i];
        int32_t* const io = in.data() + i * (size_t) io_stride(rows);
        std::copy_n(tokens + ch.row, ch.rows, io);
        for (int r = -1; r < ch.rows; ++r) io[rows + 1 + r] = (int32_t) (g.pos + ch.row + r);
    }
    return in;
}

RunningLayout running_layout(const Spec& s, bool drafts) {
    return {(size_t) (s.gdp_layers * s.gdp_state()) * 4, (size_t) (s.gdp_layers * s.gdp_tail()) * 4, drafts ? (size_t) s.width * 4 : 0};
}

int next_expert_layer(const Weights& w, size_t at) {
    for (; at < w.blocks.size(); ++at)
        if (w.blocks[at].moe.layer >= 0) return w.blocks[at].moe.layer;
    return -1;
}

namespace {

/// Chunk `i` of a group: its scratch at its inputs and its half of the streams, and where its rows wait in RAM.
struct Pass {
    const Card& c;
    const ReadPlan& r;
    const ReadGroup& g;
    Program& p;

    int64_t run_rows() const { return (int64_t) r.b.run_chunks * r.b.rows; }
    size_t run_start(size_t i) const { return i / (size_t) r.b.run_chunks * (size_t) r.b.run_chunks; }

    Scratch scratch(size_t i) const {
        Scratch s = r.b.s;
        s.streams = r.b.streams[i & 1];
        s.tokens = r.b.io + (int64_t) i * io_stride(r.b.rows), s.pos = s.tokens + r.b.rows + 1;
        return s;
    }
    float* waiting(size_t i) const { return r.ram + (int64_t) i * r.b.rows * kStreams * c.spec.width; }
    size_t bytes(size_t i) const { return (size_t) g.chunks[i].rows * kStreams * c.spec.width * 4; }

    void rows_in(size_t i) const {
        const int half = (int) (i & 1);
        on(p, kRowsIn).wait(kRowsOut0 + half);   // the buffer's last rows are out
        on(p, kRowsIn).copy(r.b.streams[half], waiting(i), bytes(i), Way::HostToCard);
        on(p, kRowsIn).signal(kRowsIn0 + half);
        on(p).wait(kRowsIn0 + half);
    }
    void rows_out(size_t i) const {
        const int half = (int) (i & 1);
        on(p).signal(kComputed0 + half);
        on(p, kRowsOut).wait(kComputed0 + half);
        on(p, kRowsOut).copy(waiting(i), r.b.streams[half], bytes(i), Way::CardToHost);
        on(p, kRowsOut).signal(kRowsOut0 + half);
        on(p).wait(kRowsOut0 + half);   // whatever fills the buffer next comes after
    }
    /// The inputs of block w's experts from chunk i's streams into stash `which`.
    void experts_in(const ExpertWeights& w, int which, size_t i) const {
        const Spec& m = c.spec;
        const Chunk& ch = g.chunks[i];
        const ReadBuffers::Stash& t = r.b.stash[which];
        int32_t* ids = t.ids + ch.row * m.used;
        if (ch.rows <= kRows) return on(p).fill(ids, 0xFF, (size_t) ch.rows * m.used * 4);
        const Scratch s = scratch(i);
        const Forward f{c, s, p, ch.rows};
        f.main().launch<&read_norm>(s.streams, w.read, w.norm, m.eps, ch.rows, m.width, s.moe_in);
        f.bf16(w.router, s.moe_in, s.route);
        f.main().launch<&bk::router_select>(s.route, w.bias, ch.rows, router_args(m), ids, t.share + ch.row * m.used);
        f.bf16(w.down, s.moe_in, s.latent);
        f.main().launch<&mxp::quantize_tokens_at>(s.latent, ch.rows, m.latent, m.latent,
                                                  t.latent + (int64_t) (i / (size_t) r.b.run_chunks) * r.b.latent_stride, run_rows(),
                                                  ch.row - g.chunks[run_start(i)].row);
    }
    /// The experts of the run that starts at chunk i, from stash `which`: the pairs by expert, kPiece of them at a time.
    void run_experts(int which, size_t i) const {
        const Spec& m = c.spec;
        const ReadBuffers::Stash& t = r.b.stash[which];
        const Scratch::Sorted& o = r.b.run;
        const Chunk &a = g.chunks[i], &z = g.chunks[std::min(g.chunks.size(), i + (size_t) r.b.run_chunks) - 1];
        const int rows = (int) (z.row + z.rows - a.row), pairs = rows * m.used;
        for (int e = 0; e < expert_groups(m); ++e) on(p).wait(kExpertsIn0 + e);
        on(p).launch<&bk::moe_sort>(t.ids + a.row * m.used, rows, m.used, m.experts, o.scratch, o.bounds, o.row, o.to, o.expert);
        for (int at = 0; at < pairs; at += kPiece) {
            const int n = std::min(kPiece, pairs - at);
            const int32_t *first = r.b.piece_bounds, *end = first + m.experts;
            on(p).launch<&clip_bounds>(o.bounds, m.experts, at, n, r.b.piece_bounds);
            on(p).launch<&mxp::plan_blocks>(first, m.experts, r.b.piece_blocks);
            const mxp::Product up =
                experts_up(m, r.b.slots, {first, r.b.piece_blocks, n},
                           t.latent + (int64_t) (i / (size_t) r.b.run_chunks) * r.b.latent_stride, run_rows(), o.row + at, o.hidden);
            on(p).launch<&mxp::run>(up);
            on(p).launch<&relu2_routed_range>(o.hidden, m.expert_ff, first, end, n, m.clamp);
            on(p).launch<&mxp::quantize_range>(o.hidden, m.expert_ff, m.expert_ff, o.mid, kPiece, first, end, n);
            on(p).launch<&mxp::run>(experts_down(m, up, o.mid, kPiece, o.to + at, r.b.pairs));
        }
    }
    /// Layer `at`'s state after a chunk that ends at a stop.
    void keep_state(int stop, int64_t at) const {
        const size_t state = (size_t) c.spec.gdp_state() * 4, tail = (size_t) c.spec.gdp_tail() * 4;
        uint8_t* to = r.stops[(size_t) stop];
        on(p).copy(to + (size_t) at * state, c.state.gdp + at * c.spec.gdp_state(), state, Way::CardToHost);
        on(p).copy(to + running_layout(c.spec, false).states + (size_t) at * tail, c.state.tail + at * c.spec.gdp_tail(), tail,
                   Way::CardToHost);
    }
    /// The attention rows of positions [from, to) between the cache and its whole copy on the card.
    void cache_rows(const SdsaCache& k, int64_t from, int64_t to, bool in) const {
        const int64_t row = (int64_t) kv_row_bytes(k.fmt), mid = std::clamp(k.card_rows, from, to);
        const auto part = [&](int64_t a, int64_t b, uint8_t* home, Way way) {
            uint8_t* copy = r.b.kv + a * row;
            on(p).copy(in ? copy : home, in ? home : copy, (size_t) ((b - a) * row), way);
        };
        part(from, mid, k.kv + from * row, Way::CardToCard);
        part(mid, to, k.kv_host + (mid - k.card_rows) * row, in ? Way::HostToCard : Way::CardToHost);
    }
};

}  // namespace

Program first_inputs_program(const Card& c, const ReadPlan& r, const ReadGroup& g, const std::vector<Overlay>& pictures) {
    Program p;
    const BlockWeights& first = c.w.blocks.front();
    if (first.moe.layer < 0) return p;
    const Pass pass{c, r, g, p};
    for (size_t i = 0; i < g.chunks.size(); ++i) {
        const Scratch s = pass.scratch(i);
        Forward{c, s, p, g.chunks[i].rows}.embed(overlays_in(pictures, g.pos + g.chunks[i].row, g.chunks[i].rows, c.spec.width));
        pass.experts_in(first.moe, 0, i);
    }
    return p;
}

Program pass_program(const Card& c, const ReadPlan& r, const ReadGroup& g, size_t at, const std::vector<Overlay>& pictures) {
    Program p;
    const Pass pass{c, r, g, p};
    const Spec& m = c.spec;
    const BlockWeights& b = c.w.blocks[at];
    const BlockWeights* const next = at + 1 < c.w.blocks.size() ? &c.w.blocks[at + 1] : nullptr;
    const int which = (int) (at & 1);
    // with rows in RAM an attention's pass reads them from one whole copy on the card
    const SdsaCache* const home = b.block.mixer == Mixer::Attention && r.b.kv ? &c.state.caches[(size_t) b.block.state] : nullptr;
    State state = c.state;
    if (home != nullptr) {
        pass.cache_rows(*home, 0, g.pos, true);
        SdsaCache& whole = state.caches[(size_t) b.block.state];
        whole.kv = r.b.kv, whole.kv_host = nullptr, whole.card_rows = INT64_MAX;
    }
    const Card here{c.spec, c.w, state, c.experts, c.use, c.stage_fork, c.stage_join};
    for (size_t i = 0; i < g.chunks.size(); ++i) {
        const Chunk& ch = g.chunks[i];
        const int64_t pos = g.pos + ch.row;
        const bool moe = b.moe.layer >= 0;
        if (moe && i == pass.run_start(i)) pass.run_experts(which, i);
        const Scratch s = pass.scratch(i);
        const Forward f{here, s, p, ch.rows};
        if (at == 0) f.embed(overlays_in(pictures, pos, ch.rows, m.width));
        else pass.rows_in(i);
        const int64_t row = ch.row - g.chunks[pass.run_start(i)].row;
        const bool ran = moe && ch.rows > kRows;
        f.block(b, keys_bound(pos + ch.rows - 1, r.set.context), false, ran ? r.b.pairs + row * m.used * m.latent : nullptr,
                ran ? r.b.stash[which].share + ch.row * m.used : nullptr);
        if (next != nullptr && next->moe.layer >= 0) pass.experts_in(next->moe, which ^ 1, i);
        if (ch.stop >= 0 && b.block.mixer == Mixer::DeltaProduct) pass.keep_state(ch.stop, b.block.state);
        if (next == nullptr) {
            f.final_norm();
            if (r.set.drafts > 0) {
                draft_keys(here, s, r.one, s.final, ch.rows, pos > 0, p);
                const RunningLayout l = running_layout(m, true);
                if (ch.stop >= 0)
                    on(p).copy(r.stops[(size_t) ch.stop] + l.states + l.tails, c.state.last, l.last, Way::CardToHost);
            }
        }
        pass.rows_out(i);
    }
    if (home != nullptr) pass.cache_rows(*home, g.pos, g.pos + g.rows, false);
    if (b.moe.layer >= 0) on(p).signal(kPassDone);
    return p;
}

}  // namespace basalt::mistral5
