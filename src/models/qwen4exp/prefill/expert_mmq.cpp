#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cstring>

namespace basalt::prefill {
using namespace detail;

void Prefill::Run::Chunk::Experts::Group::prepare_products() {
    if (use_mmq) {
        // the layer's activations as q8_1 rows in expert order, straight from `mixed`
        if (!fp4_l) mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
        // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
        // reads the group's own quantized H)
        const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
        m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
        for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
        m.bounds_host[n] = (int32_t) rows_local;
        for (size_t g = 0; g < ng; ++g)
            for (size_t i = 0; i <= MMQ_GROUP; ++i)
                m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                    m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
        if (mmq_group_scratch()) {
            // Split a group into runs of at most group_rows_cap rows. Every expert has at most T rows, so a run
            // always fits. Each run gets a relative bounds table after the groups' tables, in bounds_host.
            mmq_runs.clear();
            run_first.assign(ng, -1);
            run_last.assign(ng, -1);
            const size_t cap = group_rows_cap((size_t) T, m.g->n_expert);
            for (size_t g = 0; g < ng; ++g) {
                const size_t first = g * MMQ_GROUP, end = std::min(n, first + MMQ_GROUP);
                size_t cur = first;
                int32_t row0 = m.bounds_host[cur], maxr = m.cnt[(size_t) order[cur]];
                auto close_run = [&](size_t stop) {
                    MmqRun r;
                    r.j0 = (int) cur; r.j1 = (int) stop; r.row0 = row0;
                    r.rows = m.bounds_host[stop] - row0; r.max_rows = maxr;
                    r.rel = (int) m.bounds_host.size();
                    for (size_t i = cur; i <= stop; ++i) m.bounds_host.push_back(m.bounds_host[i] - row0);
                    if (run_first[g] < 0) run_first[g] = (int) mmq_runs.size();
                    run_last[g] = (int) mmq_runs.size();
                    mmq_runs.push_back(r);
                };
                for (size_t e = first; e < end; ++e) {
                    const int32_t c = m.cnt[(size_t) order[e]];
                    const int32_t rows = m.bounds_host[e + 1] - row0;
                    if (cur < e && (size_t) rows > cap) {
                        close_run(e);
                        cur = e;
                        row0 = m.bounds_host[e];
                        maxr = c;
                    } else {
                        maxr = std::max<int32_t>(maxr, c);
                    }
                }
                close_run(end);
            }
        }
        if (grp_mapped) {
            int32_t* bh = m.grp_host + 3 * m.grp_tk;
            std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
            copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
        } else {
            cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4,
                            cudaMemcpyHostToDevice, m.cs);
        }
        if (fp4_l) {   // the activations as FP4, once per token: the gate/up product reads a row's token
            const Fp4Ptrs fp = fp4_ptrs(m.Xq, m.Hq, m.T, m.g->n_expert);
            fp4::quantize_tokens(m.mixed, T, N, N, fp.a4x, fp.gsx, m.cs);
        }
    } else {
        gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
    }
    // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
}

void Prefill::Run::Chunk::Experts::Group::flush() {
    if (fp4_l) { fp4_flush(); return; }
    if (gg.n <= gg.first) return;
    const auto& f = lay.fmt[(size_t) l];
    if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
        cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);
    }
    float* sc = f.tail ? grp_scales(m.grp_d) : nullptr;
    if (!mmq::gather_native_group(gg, f.up_off, mmq_gb, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                  m.grp_d, mmq_db, m.cs, sc ? f.bytes - f.tail : 0, sc, mmq_ub)) {
        for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
            const uint8_t* b = gg.blob[i];
            mmq::gather_native(b, b + f.up_off, mmq_gb, b + f.down_off, mmq_db,
                               m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                               sc ? b + f.bytes - f.tail : nullptr, sc ? sc + 4 * i : nullptr, mmq_ub);
        }
    }
    if (gg_nslots > 0) {
        const int rel = gg_slots[gg_nslots - 1];
        cudaEventRecord(m.used[rel], m.cs);
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
    }
    gg_nslots = 0;
    gg.first = gg.n;
}

bool Prefill::Run::Chunk::Experts::Group::compute_mmq(size_t j, const uint8_t* blob_dev, int slot) {
    // gather the expert into its group slot (GGUF blocks, unchanged or converted)
    const size_t q = j % MMQ_GROUP;
    if (group_gather) {
        gg.blob[q] = blob_dev;
        gg.n = (int) q + 1;
        if (slot >= 0) gg_slots[gg_nslots++] = slot;
        if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
        flush();
        gg = mmq::GatherGroup{};
    } else if (lay.native) {
        const auto& f = lay.fmt[(size_t) l];
        mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gb, blob_dev + f.down_off,
                           mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                           f.tail ? blob_dev + f.bytes - f.tail : nullptr,
                           grp_scales(m.grp_d) + 4 * q, mmq_ub);
    } else {
        mmq::gather_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
    }
    if (slot >= 0 && !group_gather) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
    const size_t j0 = j - q, g = j0 / MMQ_GROUP;
    if (mmq_group_scratch()) {
        // One launch per run: GU/H/Hq hold the run's own rows, the bounds are relative to its first row, and the
        // down product maps those rows back to the layer's Dm through the identity table's offset.
        const int ngx = (int) (q + 1);
        cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
        cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
        const bool scaled = lay.native && lay.fmt[(size_t) l].tail != 0;
        for (int r = run_first[g]; r <= run_last[g]; ++r) {
            const MmqRun& run = mmq_runs[(size_t) r];
            const int nrun = run.j1 - run.j0;
            if (run.rows <= 0 || nrun <= 0) continue;
            const size_t slot0 = (size_t) (run.j0 - j0);   // the group buffer holds 16 slots, not the layer's experts
            const int32_t* rel = m.bounds_dev + run.rel;
            // Compact the run's activation rows: Xq is block-column major over the layer's rows, while the run's
            // product is sized to its own rows. Hq is already compact because it is H of one group.
            mmq::gather_q8(m.Xq, T * K, m.ids_identity + run.row0, m.XqRun, run.rows, N, m.cs);
            mmq::Product gu;
            gu.w = m.grp_gu + slot0 * mmq_gub; gu.type = mmq_gt; gu.w_rows = 1280; gu.w_cols = N;
            gu.expert_bytes = mmq_gub; gu.n = nrun;
            gu.xq = m.XqRun; gu.bounds = rel; gu.ids = m.ids_identity;
            gu.total_rows = run.rows; gu.max_rows = run.max_rows;
            gu.dst = m.GU; gu.ld_dst = 1280;
            if (mmq_ut != mmq_gt) {
                gu.w_rows = 640;
                m.mmq_ctx->run(gu, m.cs);
                gu.w = m.grp_gu + slot0 * mmq_gub + mmq_gb;
                gu.type = mmq_ut; gu.dst = m.GU + 640;
            }
            m.mmq_ctx->run(gu, m.cs);
            mmq::swiglu(m.GU, m.H, run.rows, 640, !lay.native, m.cs,
                        scaled ? grp_scales(m.grp_d) + 4 * slot0 : nullptr, rel, nrun);
            mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, 640, 640, run.rows, m.cs);
            mmq::Product dn;
            dn.w = m.grp_d + slot0 * mmq_db; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = 640;
            dn.expert_bytes = mmq_db; dn.n = nrun; dn.xq = m.Hq; dn.bounds = rel;
            dn.ids = m.ids_identity; dn.total_rows = run.rows; dn.max_rows = run.max_rows;
            dn.dst = m.Dm + (size_t) run.row0 * N; dn.ld_dst = N;
            m.mmq_ctx->run(dn, m.cs);
        }
        return true;
    }
    // the group's products: gate/up, swiglu, the group's H to q8_1, down
    const size_t n = order.size();
    const int ngx = (int) (q + 1);
    const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
    int64_t maxr = 0;
    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
    // the zeroed tail after the group's last expert (see MMQ_TAIL)
    cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
    cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
    mmq::Product gu;
    gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 1280; gu.w_cols = N; gu.expert_bytes = mmq_gub;
    gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
    gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = 1280;
    if (mmq_ut != mmq_gt) {   // gate rows and up rows of two types: a product each, into the two halves of GU
        gu.w_rows = 640;
        m.mmq_ctx->run(gu, m.cs);
        gu.w = m.grp_gu + mmq_gb; gu.type = mmq_ut; gu.dst = m.GU + 640;
    }
    m.mmq_ctx->run(gu, m.cs);
    const bool scaled = lay.native && lay.fmt[(size_t) l].tail != 0;
    mmq::swiglu(m.GU + r0 * 1280, m.H + r0 * 640, nr, 640, !lay.native, m.cs,
                scaled ? grp_scales(m.grp_d) : nullptr,
                m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1), ngx);
    mmq::quantize(m.H + r0 * 640, nullptr, m.Hq, mmq_dt, 640, 640, nr, m.cs);
    mmq::Product dn;
    dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = 640; dn.expert_bytes = mmq_db;
    dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
    dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
    dn.ld_dst = N;
    m.mmq_ctx->run(dn, m.cs);
    return true;

}

}  // namespace basalt::prefill
