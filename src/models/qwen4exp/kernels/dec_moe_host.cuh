// src/models/qwen4exp/kernels/dec_moe_host.cuh - the decode MoE tail's launchers, on dec_moe.cuh and dec_moe_kernels.cuh (one TU: dec_moe.cu).
#pragma once

namespace basalt::kernels {

int dec_moe_route_blocks(int n_tok, int n_embd) { return 1 + (n_tok * n_embd + kDmThreads - 1) / kDmThreads; }

void dec_moe_route(const DmRouteArgs& a, void* stream) {
    if (a.n_tok * a.k > kDmCap || a.n_embd % kDmThreads != 0) {
        basalt::log::error("basalt", "dec_moe_route: %d entries / n_embd %d", a.n_tok * a.k, a.n_embd);
        std::exit(1);
    }
    const dim3 grid((unsigned) dec_moe_route_blocks(a.n_tok, a.n_embd));
    dm_route_kernel<<<grid, kDmThreads, 0, (cudaStream_t) stream>>>(a);
    check("dec_moe_route");
}

void dec_moe_stage(const DmRouteArgs& a, uint8_t* staging, int64_t stride, int64_t blob_bytes, int blocks, void* stream) {
    if (a.n_tok * a.k > kDmCap || a.stage_src == nullptr || a.stage_k == nullptr || blob_bytes % 16 != 0 ||
        stride % 128 != 0 || stride < dec_moe_stage_stride(blob_bytes) || blocks < 1) {
        basalt::log::error("basalt", "dec_moe_stage: %d entries, blob %lld, stride %lld", a.n_tok * a.k,
                           (long long) blob_bytes, (long long) stride);
        std::exit(1);
    }
    dm_stage_kernel<<<(unsigned) blocks, kDmThreads, 0, (cudaStream_t) stream>>>(a, staging, (long long) stride,
                                                                                (long long) blob_bytes);
    check("dec_moe_stage");
}

bool dec_moe_glue_ok(const NativeExpertLayout& L) {
    bool tg = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 ||
              L.gu_type == 23 || L.gu_type == 42;
    if (L.up_type != L.gu_type) {
        tg = false;
        switch (L.gu_type * 100 + L.up_type) {
#define MIX_OK(TG, TU) case TG * 100 + TU: tg = true; break;
            GU_MIX(MIX_OK)
#undef MIX_OK
            default: break;
        }
    }
    bool td = false;
    switch (L.d_type) {
#define DM_OK(T) case T: td = kSplit<T>; break;
        DM_D_FMTS(DM_OK)
#undef DM_OK
        default: break;
    }
    const bool t1 = L.gu_type == 8 || L.gu_type == 40 || L.gu_type == 13 || L.gu_type == 14;   // gate/up without gu2 row pairs: dm_glue_gu1_kernel
    return (tg || t1) && td && (t1 || gu2_usable(L)) && L.n_ff == 640 && native_grouped_gu2() >= 2 && !iq_old_kernels() && !native_grouped_v1() &&
           native_expert_phase() == 0;
}

void dec_moe_glue(const NativeExpertLayout& L, const DmGlueArgs& a_in, void* scratch, float* out, int cap, void* stream) {
    const DmGlueArgs& a = a_in;
    if (a.n_tok * a.k > kDmCap || cap < 1 || cap > kDmCap || a.n_tok > kDmGlueTokens || a.n_expert > kDmGlueExperts) {
        basalt::log::error("basalt", "dec_moe_glue: %d entries, cap %d, %d tokens, %d experts", a.n_tok * a.k, cap, a.n_tok,
                     a.n_expert);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const int gy = g_dec_gy > 0 ? std::min(cap, g_dec_gy) : cap;
    const int ir = (L.gu_type == 8 || L.gu_type == 40 || L.gu_type == 13 || L.gu_type == 14) ? GU_ROWS : GU2_ROWS;   // rows an item: dm_glue_gu1_kernel's, dm_glue_gu_kernel's
    const int items = (int) ((2 * L.n_ff + ir - 1) / ir) * cap;
    auto go = [&](auto kernel, int resident) {
        const int nb = std::max(1, std::min(items, resident)) + (a.ring_on ? 1 : 0);
        launch_dependent(kernel, dim3((unsigned) nb), s, a, L, gate, up, hq);
    };
    if (L.up_type != L.gu_type) {
        switch (L.gu_type * 100 + L.up_type) {
#define GLUE_MIX(TG, TU) case TG * 100 + TU: go(dm_glue_gu_kernel<TG, TU>, dm_glue_blocks<TG, TU>()); break;
            GU_MIX(GLUE_MIX)
#undef GLUE_MIX
            default: basalt::log::error("basalt", "dec_moe_glue: gate %d / up %d", L.gu_type, L.up_type); std::exit(1);
        }
    } else
    switch (L.gu_type) {
        case 8:  go(dm_glue_gu1_kernel<8>, dm_glue1_blocks<8>()); break;
        case 40: go(dm_glue_gu1_kernel<40>, dm_glue1_blocks<40>()); break;
        case 13: go(dm_glue_gu1_kernel<13>, dm_glue1_blocks<13>()); break;
        case 14: go(dm_glue_gu1_kernel<14>, dm_glue1_blocks<14>()); break;
        case 16: go(dm_glue_gu_kernel<16>, dm_glue_blocks<16>()); break;
        case 17: go(dm_glue_gu_kernel<17>, dm_glue_blocks<17>()); break;
        case 18: go(dm_glue_gu_kernel<18>, dm_glue_blocks<18>()); break;
        case 21: go(dm_glue_gu_kernel<21>, dm_glue_blocks<21>()); break;
        case 22: go(dm_glue_gu_kernel<22>, dm_glue_blocks<22>()); break;
        case 23: go(dm_glue_gu_kernel<23>, dm_glue_blocks<23>()); break;
        case 42: go(dm_glue_gu_kernel<42>, dm_glue_blocks<42>()); break;
        default: basalt::log::error("basalt", "dec_moe_glue: gate/up %d", L.gu_type); std::exit(1);
    }
    check("dec_moe_glue/gu");
    const DmPlan* P = a.plan;
    const long long nh = (long long) cap * L.n_ff;
    launch_dependent(swiglu_q8_1_entries_pdl_kernel, dim3((unsigned) ((nh + 255) / 256)), s, (const float*) gate,
                     (const float*) up, (const int32_t*) P->start, (const int32_t*) P->counts, (int) L.n_ff, hq);
    check("dec_moe_glue/swiglu");
    const int d_rows = kDown40Type(L.d_type) ? 32 : (L.d_type == 42 ? 16 : 8);
    const dim3 gd((unsigned) ((L.n_embd + d_rows - 1) / d_rows), (unsigned) gy);
    switch (L.d_type) {
#define DM_DOWN(T) case T: launch_down<T>(gd, s, P->ptr, P->start, P->counts, P->dst, hq, L, out, true); break;
        DM_D_FMTS(DM_DOWN)
#undef DM_DOWN
        default: basalt::log::error("basalt", "dec_moe_glue: down %d", L.d_type); std::exit(1);
    }
    check("dec_moe_glue/down");
}

void dec_moe_wait(const DmPlan* plan, const volatile uint32_t* host_flag_m, uint32_t ring, void* stream,
                  unsigned long long* stats, int layer, bool trigger) {
    launch_pdl(dm_wait_kernel, dim3(1), dim3(1), 0, (cudaStream_t) stream, plan, host_flag_m, ring, stats, layer, trigger);
    check("dec_moe_wait");
}

std::string dec_moe_stats_text(const unsigned long long* w, double windows) {
    std::string s;
    char buf[256];
    double layers = 0.0, waited = 0.0, own = 0.0, cpu = 0.0;
    for (int l = 0; l < kDmStatLayers; ++l) {
        const unsigned long long* c = w + kDmStatLayer + kDmStatPerLayer * l;
        layers += (double) c[0]; waited += (double) c[1]; own += (double) c[2]; cpu += (double) c[3];
    }
    if (layers == 0.0) return s;
    std::snprintf(buf, sizeof buf, "  total: %.3f ms/window waited for the CPU pool, the card's own work done %.2f us after the "
                  "doorbell, %4.1f%% of the layers with CPU entries\n", waited / windows / 1e6, own / layers / 1e3,
                  100.0 * cpu / layers);
    s += buf;
    s += "  per layer wait us:";
    for (int l = 0; l < kDmStatLayers; ++l) {
        const unsigned long long* c = w + kDmStatLayer + kDmStatPerLayer * l;
        if (c[0] == 0) continue;
        std::snprintf(buf, sizeof buf, " %.1f", (double) c[1] / (double) c[0] / 1e3);
        s += buf;
    }
    s += "\n  CPU entries -> landed after the doorbell:";
    for (int b = 1; b < 8; ++b) {
        const unsigned long long* c = w + kDmStatCpu + 2 * b;
        if (c[0] == 0) continue;
        std::snprintf(buf, sizeof buf, " %d%s: %.2f/window %.1f us;", b, b == 7 ? "+" : "", (double) c[0] / windows,
                      (double) c[1] / (double) c[0] / 1e3);
        s += buf;
    }
    s += "\n";
    return s;
}

bool dec_moe_formats_ok(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, int up_type) {
    if (up_type >= 0 && up_type != gu_type) {
        bool mix = false;
        switch ((gu_type * 100 + up_type) * 100 + d_type) {
#define DM_MIX_OK(TG, TU, TD) case (TG * 100 + TU) * 100 + TD: mix = true; break;
            DM_MIX(DM_MIX_OK)
#undef DM_MIX_OK
            default: break;
        }
        return mix && n_ff == 640 && n_embd == 2560 && !iq_old_kernels() && !native_grouped_v1();
    }
    bool gu = false, d = false;
    switch (gu_type) {
#define DM_OK(T) case T: gu = kSplit<T>; break;
        DM_GU_FMTS(DM_OK)
#undef DM_OK
        default: break;
    }
    switch (d_type) {
#define DM_OK(T) case T: d = true; break;
        DM_D_FMTS(DM_OK)
#undef DM_OK
        default: break;
    }
    bool pair = false;
    switch (gu_type * 100 + d_type) {
#define DM_PAIR_OK(TG, TD) case TG * 100 + TD: pair = true; break;
        DM_PAIRS(DM_PAIR_OK)
#undef DM_PAIR_OK
        default: break;
    }
    return pair && gu && d && n_ff == 640 && n_embd % 256 == 0 && !iq_old_kernels() && !native_grouped_v1();
}

}  // namespace basalt::kernels
