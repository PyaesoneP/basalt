// src/core/expert_read_plan.cpp - how an expert's bytes are read from its file (see the header).
#include "basalt/core/expert_read_plan.hpp"

#include <algorithm>

namespace basalt::core {

bool direct_span(const FilePiece (&p)[3]) {
    return p[0].direct >= 0 && p[1].direct >= 0 && p[2].direct >= 0 && p[0].fd == p[1].fd && p[1].fd == p[2].fd;
}

namespace {

void aligned_span(const FilePiece (&p)[3], uint64_t& alo, uint64_t& ahi) {
    uint64_t lo = ~0ull, hi = 0;
    for (const FilePiece& x : p) { lo = std::min(lo, x.offset); hi = std::max(hi, x.offset + x.bytes); }
    alo = lo & ~4095ull;
    ahi = (hi + 4095ull) & ~4095ull;
}

}  // namespace

int ChunkPlan::count() const {
    int n = 0;
    for (uint64_t a = alo; a < ahi; a += per) ++n;
    return n;
}

ChunkPlan chunks_of(const FilePiece (&p)[3], uint64_t parts) {
    ChunkPlan c;
    aligned_span(p, c.alo, c.ahi);
    c.per = (((c.ahi - c.alo) / parts) + 4095ull) & ~4095ull;
    return c;
}

ChunkPlan chunks_near(const FilePiece (&p)[3], uint64_t chunk) {
    uint64_t alo = 0, ahi = 0;
    aligned_span(p, alo, ahi);
    return chunks_of(p, std::max<uint64_t>(1, (ahi - alo + chunk / 2) / chunk));
}

bool ahead_stale(int64_t key, int64_t n_expert, int64_t layer, const int32_t* experts, int n) {
    if (key < 0) return true;
    const int64_t l = key / n_expert, e = key % n_expert;
    if (l > layer) return false;   // a later layer: still a prediction
    if (l == layer)
        for (int i = 0; i < n; ++i)
            if (experts[i] == e) return false;
    return true;
}

size_t stage_victim(const std::vector<StageSlot>& slots, uint64_t gen) {
    size_t pick = slots.size();
    for (size_t i = 0; i < slots.size(); ++i)
        if (slots[i].gen + kStageAge <= gen && (pick == slots.size() || slots[i].gen < slots[pick].gen)) pick = i;
    return pick;
}

}  // namespace basalt::core
