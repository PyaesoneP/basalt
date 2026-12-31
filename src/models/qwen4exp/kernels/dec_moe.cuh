// src/models/qwen4exp/kernels/dec_moe.cuh - see include/basalt/models/qwen4exp/kernels/dec_moe.hpp.  The decode MoE tail's device code: types, helpers and
// kernel templates, with no kernel of its own in it, so a TU that includes it compiles only the kernels it names.  The kernels
// are in dec_moe_kernels.cuh, the launchers in dec_moe_host.cuh.
#pragma once
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int kDmThreads = 256;

__device__ __forceinline__ unsigned long long dm_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// DM_WAIT_STATS: one layer's times (S[0] doorbell, S[1] the card's own work done, S[2] the CPU pool landed) into the
// counters; one thread, after every time is stored
__device__ void dm_stat_record(unsigned long long* S, const DmPlan* plan, int layer) {
    const int nc = plan->counts[2];
    const unsigned long long tr = S[0], tc = S[1], tl = S[2];
    if (nc > 0) {
        unsigned long long* c = S + kDmStatCpu + 2 * min(nc, 7);
        c[0] += 1; c[1] += tl > tr ? tl - tr : 0ull;
    }
    if (layer >= 0 && layer < kDmStatLayers) {
        unsigned long long* l = S + kDmStatLayer + kDmStatPerLayer * layer;
        l[0] += 1; l[1] += nc > 0 && tl > tc ? tl - tc : 0ull; l[2] += tc > tr ? tc - tr : 0ull; l[3] += nc > 0;
    }
}

// ---------------------------------------------------------------- tier plan
// Entry i (tid < n) of kind `want`: its group (distinct ids in routing order) and position.  s_* are block arrays.
// Writes start[0..ng], and per entry pos[i] (its place in the entry list) for entries of kind `want`, -1 else.
__device__ __forceinline__ void dm_group(const int32_t* s_ids, const int32_t* s_kind, int n, int want, int tid,
                                         int32_t* s_first, int32_t* s_cnt, int32_t* s_gstart, int32_t* s_gidx,
                                         int32_t* s_pos, int32_t* start, int32_t* s_ng, int32_t* s_ne) {
    int first = tid, rank = 0, cnt = 0;
    const bool mine = tid < n && s_kind[tid] == want;
    if (mine) {
        const int32_t e = s_ids[tid];
        for (int j = 0; j < n; ++j)
            if (s_ids[j] == e && s_kind[j] == want) {
                if (j < first) first = j;
                if (j < tid) ++rank;
                ++cnt;
            }
    }
    if (tid < kDmCap) {
        s_first[tid] = mine && first == tid;
        s_cnt[tid] = mine && first == tid ? cnt : 0;
    }
    __syncthreads();
    if (mine && first == tid) {
        int gi = 0, es = 0;
        for (int j = 0; j < tid; ++j) { gi += s_first[j]; es += s_cnt[j]; }
        s_gidx[tid] = gi;
        s_gstart[tid] = es;
        start[gi] = es;
    }
    __syncthreads();
    if (tid < kDmCap) s_pos[tid] = mine ? s_gstart[first] + rank : -1;
    if (tid == 0) {
        int ng = 0, ne = 0;
        for (int j = 0; j < n; ++j) { ng += s_first[j]; ne += s_cnt[j]; }
        start[ng] = ne;
        *s_ng = ng;
        *s_ne = ne;
    }
    __syncthreads();
}

// dm_group's plan from a key array (the id of a device entry, -1 else; padded to a multiple of four) read four
// entries at a time.  Leaves s_pos to the caller (no closing barrier): entry tid's place is s_gstart[first] + rank.
__device__ __forceinline__ void dm_group_keys(const int32_t* s_key, int n, int tid, int32_t* s_first, int32_t* s_cnt,
                                              int32_t* s_gstart, int32_t* s_gidx, int32_t* start, int32_t* s_ng,
                                              int32_t* s_ne, int& first_out, int& rank_out) {
    static_assert(kDmCap == 128, "the scan takes four entries a lane");
    int first = tid, rank = 0, cnt = 0;
    const int32_t e = tid < n ? s_key[tid] : -1;
    const bool mine = e >= 0;
    if (mine) {
        const int n4 = (n + 3) & ~3;
#pragma unroll 4
        for (int j = 0; j < n4; j += 4) {
            const int4 k4 = *(const int4*) (s_key + j);
            const bool m0 = k4.x == e, m1 = k4.y == e, m2 = k4.z == e, m3 = k4.w == e;
            first = m3 && j + 3 < first ? j + 3 : first;
            first = m2 && j + 2 < first ? j + 2 : first;
            first = m1 && j + 1 < first ? j + 1 : first;
            first = m0 && j < first ? j : first;
            rank += (m0 && j < tid) + (m1 && j + 1 < tid) + (m2 && j + 2 < tid) + (m3 && j + 3 < tid);
            cnt += (int) m0 + (int) m1 + (int) m2 + (int) m3;
        }
    }
    const bool is_first = mine && first == tid;
    if (tid < kDmCap) {
        s_first[tid] = is_first;
        s_cnt[tid] = is_first ? cnt : 0;
    }
    __syncthreads();
    if (tid < 32) {
        int f[4], c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            f[q] = s_first[4 * tid + q];
            c[q] = s_cnt[4 * tid + q];
        }
        int fi = f[0] + f[1] + f[2] + f[3], ci = c[0] + c[1] + c[2] + c[3];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int fu = __shfl_up_sync(0xffffffffu, fi, d), cu = __shfl_up_sync(0xffffffffu, ci, d);
            if (tid >= d) { fi += fu; ci += cu; }
        }
        const int ng = __shfl_sync(0xffffffffu, fi, 31), ne = __shfl_sync(0xffffffffu, ci, 31);
        int gi = fi - (f[0] + f[1] + f[2] + f[3]), es = ci - (c[0] + c[1] + c[2] + c[3]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (f[q]) {
                s_gidx[4 * tid + q] = gi;
                s_gstart[4 * tid + q] = es;
                start[gi] = es;
            }
            gi += f[q];
            es += c[q];
        }
        if (tid == 0) {
            start[ng] = ne;
            *s_ng = ng;
            *s_ne = ne;
        }
    }
    __syncthreads();
    first_out = first;
    rank_out = rank;
}

// The staged share: of the layer's distinct CPU misses (an entry of kind -1 that is its expert's
// first such entry), the last stage_k[m] in routing order whose blob has a host-RAM address go to kind 1 with every
// entry of theirs (m: the layer's distinct CPU misses).  Every thread of the block calls it; q is kDmCap words of
// block scratch.  The ring's kinds and the staged copy (dm_stage_kernel) make the same split from the same ids and
// residency.
__device__ void dm_stage_split(const DmRouteArgs& a, const int32_t* s_ids, int32_t* s_kind, int n, int tid, int32_t* q) {
    if (a.stage_src == nullptr) return;
    const bool in = tid < n;
    const int32_t e = in ? s_ids[tid] : -1;
    const bool miss = in && s_kind[tid] < 0 && e >= 0 && e < a.n_expert;
    bool first = miss;
    for (int j = 0; first && j < tid; ++j)
        if (s_ids[j] == e && s_kind[j] < 0) first = false;
    if (tid < kDmCap) q[tid] = first;
    __syncthreads();
    int m = 0;
    for (int j = 0; j < n; ++j) m += q[j];
    const int k = a.stage_k[m];
    if (k <= 0) {
        __syncthreads();
        return;
    }
    bool el = first && a.stage_src[e] != 0ull;
    for (int j = 0; el && j < n; ++j)   // a group holds one entry per token
        if (j != tid && s_ids[j] == e && j / a.k == tid / a.k) el = false;
    __syncthreads();
    if (tid < kDmCap) q[tid] = el;
    __syncthreads();
    bool st = false;
    if (el) {
        int after = 0;
        for (int j = tid + 1; j < n; ++j) after += q[j];
        st = after < k;
    }
    __syncthreads();
    if (tid < kDmCap) q[tid] = st;
    __syncthreads();
    bool staged = false;
    for (int j = 0; miss && j < n; ++j)
        if (q[j] && s_ids[j] == e) staged = true;
    __syncthreads();
    if (staged) s_kind[tid] = 1;
    __syncthreads();
}

// ---------------------------------------------------------------- DEC_GLUE & 1: the route inside gate/up
// dm_route_kernel's mode 2 kinds for the ring's entries r_ids (shared memory) from the residency row res0, the counts
// into r_cnt (zeroed: CPU, card), then the ring's header and every entry's kind (mapped, and the plan's with a.kinds).
// Ends without a barrier after the header's stores.
__device__ void dm_ring_head(const DmRouteArgs& a, const int32_t* res0, int tid, const int32_t* r_ids, int32_t* r_kind,
                             int32_t* r_q, int32_t* r_cnt) {
    const int n = a.n_tok * a.k;
    if (tid < n) {
        const int32_t e = r_ids[tid];
        bool ok = e >= 0 && e < a.n_expert;
        for (int j = tid - tid % a.k; ok && j < tid; ++j) ok = r_ids[j] != e;
        r_kind[tid] = ok && res0[e] >= 0 ? 0 : -1;
    }
    __syncthreads();
    dm_stage_split(a, r_ids, r_kind, n, tid, r_q);
    if (tid < n) atomicAdd(&r_cnt[r_kind[tid] < 0 ? 0 : 1], 1);
    __syncthreads();
    if (tid < n) {
        a.ring_m->ids[tid] = r_ids[tid];
        a.ring_m->kind[tid] = r_kind[tid];
        if (a.kinds) a.plan->kind[tid] = r_kind[tid];
    }
    if (tid == 0) {
        DmRing* r = a.ring_m;
        r->n_tok = a.n_tok;
        r->layer = a.layer;
        r->n_vram = r_cnt[1];
        r->n_cpu = r_cnt[0];
        if (a.kinds) a.plan->counts[2] = r_cnt[0];
    }
}

// DEC_GLUE & 2: dm_route_kernel's mode 2 (with kinds) in one block, the mapped q8_1 rows copied from `xq` (the
// same q8_1_store bits); called after the block's pdl_wait
__device__ void dm_glue_ring(const DmRouteArgs& a, const void* xq, int tid) {
    __shared__ int32_t r_ids[kDmCap], r_kind[kDmCap], r_q[kDmCap], r_cnt[2];
    const int n = a.n_tok * a.k;
    if (tid < 2) r_cnt[tid] = 0;
    const int n16 = a.n_tok * (a.n_embd / 32) * 36 / 16;
    if (tid < n) r_ids[tid] = __ldcg(a.ids + tid);
    __syncthreads();
    dm_ring_head(a, a.res0, tid, r_ids, r_kind, r_q, r_cnt);
    if (a.rows) {   // the q8_1 rows, 16 bytes at a time (a row is n_embd / 32 blocks of 36 bytes)
        for (int i = tid; i < n16; i += blockDim.x) ((uint4*) a.xq_m)[i] = __ldcg((const uint4*) xq + i);
    }
    if (r_cnt[0] > 0) {
        const int n4 = a.n_tok * a.n_embd / 4;
        for (int i = tid; i < n4; i += blockDim.x) ((float4*) a.x_m)[i] = __ldcg((const float4*) a.x + i);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        if (a.stats != nullptr) a.stats[0] = dm_clock();
        __threadfence_system();
        *(volatile uint32_t*) a.host_seq_m = a.ring;
        __threadfence_system();
    }
}

__device__ __forceinline__ unsigned dm_ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// the layer's landed word, read at the kernel's start (`have`) and spun on only while it is short of `need`
__device__ __forceinline__ void dm_landed_read(const DmGlueArgs& a, unsigned& need, unsigned& have) {
    if (a.landed == nullptr) return;
    need = __ldcg(a.landed_need);
    have = dm_ld_acquire(a.landed);
}
// (the mapped stop word is read once in a while: every block polling it would crowd the link the copies come over)
__device__ __forceinline__ void dm_landed_wait(const DmGlueArgs& a, unsigned need, unsigned have) {
    if (a.landed == nullptr || have >= need) return;
    for (unsigned i = 1; dm_ld_acquire(a.landed) < need; ++i) {
        if ((i & 1023u) == 0u && a.landed_stop != nullptr && *(const volatile unsigned*) a.landed_stop == 0xffffffffu) break;
        __nanosleep(128);
    }
}

// The ring's block after a read that counts its progress (DmRouteArgs::pub_ctr), started with the read: the layer's
// residency row into shared memory (s_res: n_expert words); once the up slices are through, every token's FFN
// input rows to mapped memory while the router runs; once the router items have written xq, its q8_1 rows while the
// top-10 runs; once the ids are out, the kinds and the header, then one fence and the doorbell.  It reads nothing the
// read writes before those counts, so it needs no pdl_wait; with `reset` it zeroes them for the layer's next window.
__device__ void dm_glue_ring_pub(const DmRouteArgs& a, const void* xq, int tid, int32_t* s_res, bool reset) {
    __shared__ int32_t r_ids[kDmCap], r_kind[kDmCap], r_q[kDmCap], r_cnt[2];
    const int n = a.n_tok * a.k;
    for (int i = tid; i < a.n_expert; i += blockDim.x) s_res[i] = a.res0[i];
    if (tid < 2) r_cnt[tid] = 0;
    if (tid == 0)
        while (dm_ld_acquire(a.pub_ctr + 2) == 0u) __nanosleep(32);
    __syncthreads();
    const int n4 = a.n_tok * (a.n_embd / 4);   // the FFN input rows the CPU pool reads, 16 bytes at a time
    for (int i = tid; i < n4; i += blockDim.x) ((float4*) a.x_m)[i] = __ldcg((const float4*) a.x + i);
    if (tid == 0)
        while (dm_ld_acquire(a.pub_ctr) < a.pub_target) __nanosleep(32);
    __syncthreads();
    const int n16 = a.n_tok * (a.n_embd / 32) * 36 / 16;   // the q8_1 rows, 16 bytes at a time
    for (int i = tid; i < n16; i += blockDim.x) ((uint4*) a.xq_m)[i] = __ldcg((const uint4*) xq + i);
    if (tid == 0) {
        while (dm_ld_acquire(a.pub_ctr + 1) == 0u) __nanosleep(32);
        if (reset) {
            a.pub_ctr[0] = 0u;
            a.pub_ctr[1] = 0u;
            a.pub_ctr[2] = 0u;
        }
    }
    __syncthreads();
    if (tid < n) r_ids[tid] = __ldcg(a.ids + tid);
    __syncthreads();
    dm_ring_head(a, s_res, tid, r_ids, r_kind, r_q, r_cnt);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        if (a.stats != nullptr) a.stats[0] = dm_clock();
        *(volatile uint32_t*) a.host_seq_m = a.ring;
        __threadfence_system();
    }
}

// native_gu2_kernel's rows with the VRAM plan built in the block (dm_route_kernel's kinds and dm_group for the VRAM
// tier: an entry is the card's when its id is valid, not repeated within its token and ptab holds its blob).  The blocks
// are co-resident and loop over the (row block, group) items, so each plans once.  Two blocks an SM: the row loop
// keeps its full register budget.
//
// The plan keeps one mask of tokens per expert id (shared atomics, so no pass over the other entries); each entry
// reads its rank, its group's size and whether it opens the group off that mask.  Group indices and starts come from
// warp scans and the warp totals.  Entry order, group order and places are those of dm_group_keys.
constexpr int kDmGlueExperts = 1024;   // expert ids the mask table covers
constexpr int kDmGlueTokens = 16;      // tokens a mask holds

template<int TG, int TU = TG>
__global__ void __launch_bounds__(256, 2) dm_glue_gu_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up,
                                                            block_q8_1* __restrict__ hq) {
    __shared__ int32_t s_ids[kDmCap], s_start[kDmCap + 1], s_tok[kDmCap];
    __shared__ unsigned long long s_ptr[kDmCap];
    __shared__ uint32_t s_tab[kDmGlueExperts];
    __shared__ int2 s_wtot[4];
    __shared__ alignas(16) uint32_t s_grid_buf[gu2::Fmt2<TG>::kGridWords];
    const int tid = threadIdx.x, n = a.n_tok * a.k;
    const bool lead = blockIdx.x == 0;
    if (!lead) pdl_trigger();   // the lead block lets the SwiGLU and down launches start once the plan is out
    const int nwork = (int) gridDim.x - (a.ring_on ? 1 : 0);
    if (a.ring_on && (int) blockIdx.x == nwork) {   // the ring's block
        if (a.ring.pub_ctr != nullptr) {
            dm_glue_ring_pub(a.ring, a.xq, tid, (int32_t*) s_tab, true);
            return;
        }
        if (tid < 32 && tid * 32 < a.n_expert)   // the layer's residency row into L2
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ring.res0 + tid * 32));
        pdl_wait();
        dm_glue_ring(a.ring, a.xq, tid);
        return;
    }
    unsigned lw_need = 0u, lw_have = 0u;
    if (tid == 0) dm_landed_read(a, lw_need, lw_have);
    for (int i = tid; i < a.n_expert; i += 256) s_tab[i] = 0u;
    const uint32_t* s_grid = gu2::stage_grid<TG>(s_grid_buf, tid);
    if (tid == 0 && (int) blockIdx.x * 16 < a.n_expert)   // the layer's table into L2
        asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ptab + blockIdx.x * 16));
    const int tok = tid / a.k, warp = tid >> 5, lane = tid & 31;
    __syncthreads();   // the masks are zero before any entry marks one
    pdl_wait();
    if (tid == 0) dm_landed_wait(a, lw_need, lw_have);   // before the plan: no launch after this one reads a blob early
    // the table entry is read at once; the marking and the barrier hide its latency
    const int32_t e0 = tid < n ? __ldcg(a.ids + tid) : -1;
    const bool inr = e0 >= 0 && e0 < a.n_expert;
    const unsigned long long praw = inr ? a.ptab[e0] : 0ull;
    if (tid < n) s_ids[tid] = e0;
    const bool repeat = inr && (atomicOr(&s_tab[e0], 1u << tok) >> tok & 1u) != 0u;   // within a token
    const int s_dup = __syncthreads_or(repeat);
    // an entry counts once per token and only when ptab holds its blob (a function of the id: a mask never mixes)
    bool dup = false;
    if (s_dup != 0)
        for (int j = inr ? tok * a.k : tid; j < tid; ++j) dup |= s_ids[j] == e0;
    const bool valid = inr && praw != 0ull && !dup;
    const uint32_t bits = inr ? s_tab[e0] : 0u;
    const uint32_t low = bits & ((1u << tok) - 1u);   // the earlier tokens that route to the expert
    const bool is_first = valid && low == 0u;
    const int gcnt = is_first ? __popc(bits) : 0;
    int cinc = gcnt;
    unsigned fb = 0u;
    if (warp < 4) {   // entries are at most kDmCap
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, cinc, d);
            if (lane >= d) cinc += v;
        }
        fb = __ballot_sync(0xffffffffu, is_first);
        if (lane == 31) s_wtot[warp] = make_int2(__popc(fb), cinc);
    }
    __syncthreads();
    int g0 = 0, e_off = 0, ng = 0, ne = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int2 t = s_wtot[w];
        if (w < warp) { g0 += t.x; e_off += t.y; }
        ng += t.x;
        ne += t.y;
    }
    if (is_first) {
        const int gi = g0 + __popc(fb & ((1u << lane) - 1u)), gs = e_off + cinc - gcnt;
        s_ptr[gi] = praw;
        s_start[gi] = gs;
        int r = 0;
        for (uint32_t m = bits; m != 0u; m &= m - 1u) s_tok[gs + r++] = __ffs(m) - 1;   // the group's tokens in order
        s_tab[e0] = bits | (uint32_t) gs << 16;   // the group's start, for the lead block's places
    }
    if (tid == 0) s_start[ng] = ne;
    __syncthreads();
    if (lead) {
        DmPlan* P = a.plan;
        if (valid) {
            const int pos = (int) (s_tab[e0] >> 16) + __popc(low);
            P->dst[pos] = tid;
            P->tok[pos] = tok;
        }
        if (tid < ng) P->ptr[tid] = s_ptr[tid];
        if (tid <= ng) P->start[tid] = s_start[tid];
        if (tid == 0) {
            P->counts[0] = ng;
            P->counts[1] = ne;
        }
        __threadfence();
        __syncthreads();
        pdl_trigger();
    }
    const int nx = (int) (2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS;
    const int items = nx * ng;   // one (row block, group) item each: every group's rows spread over all blocks
    const auto* xq = (const block_q8_1*) a.xq;
    for (int it = blockIdx.x; it < items; it += nwork) {
        const int bx = it % nx, g = it / nx;
        const int row = bx * GU2_ROWS + 2 * warp;   // rows row, row + 1: both gate or both up
        if (row < 2 * L.n_ff)
            gu2::pair_gu<TG, TU>((const uint8_t*) s_ptr[g], row, s_start[g], s_start[g + 1], s_tok, xq, L, gate, up,
                                 s_grid, lane);
    }
}

// co-resident blocks on the current device, an eighth of the SMs left to the side streams (shared expert, ring)
template<int TG, int TU = TG> int dm_glue_blocks() {
    static int b[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (b[dev] == 0) {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dm_glue_gu_kernel<TG, TU>, 256, 0) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        b[dev] = std::max(1, (sms - sms / 8) * per);
    }
    return b[dev];
}

// dm_glue_gu_kernel for gate/up formats without gu2 row pairs (NVFP4): the same VRAM plan built in the block, then
// native_gu_multi_kernel's block rows (dm_gu_item, the same calls in the same order) as the items.  Four blocks an SM:
// the row loop is latency-bound and needs the occupancy more than the registers.  The blocks stay resident until the
// items run out, so an eighth of the SMs is left to the side streams (the shared expert); the items are handed out by
// a counter as blocks free up, so the blocks finish together.  The ring's block is block 1, resident from the start.
// dm_glue_gu1_kernel's item counter and finished-block count (one gate/up launch at a time on a device)
__device__ unsigned int g_dm_glue1_work[2];

template<int TG>
__global__ void __launch_bounds__(256, 4) dm_glue_gu1_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                             float* __restrict__ gate, float* __restrict__ up,
                                                             block_q8_1* __restrict__ hq);

// ---------------------------------------------------------------- the grouped rows, one work item at a time
// native_gu_multi_kernel's body for block row `rb` of one group (entries [e0, e1)): the same calls in the same order.
// gate/up row `row` (0 .. 2 n_ff: gate rows, then up rows) at `wr`, for entries [e0, e1)
// `blob` is the expert's blob (its output scales: expert_out_scale).
template<int TG, bool STAGE_GRID>
__device__ __forceinline__ void dm_gu_row(const uint8_t* wr, int row, int e0, int e1, const int32_t* __restrict__ ent_tok,
                                          const block_q8_1* __restrict__ xq, const NativeExpertLayout& L,
                                          float* __restrict__ gate, float* __restrict__ up, const uint32_t* s_grid,
                                          int lane, unsigned long long blob) {
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    [[maybe_unused]] const float sc = expert_out_scale<TG>(blob, L, is_up ? 1 : 0);
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        if (n == 1) {
            const int off1[1] = { ent_tok[e] * xb };
            float s1[1];
            row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, nb, lane, s1, s_grid);
            tail_scale<TG>(s1, sc);
            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
        } else if (n == 2) {
            const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
            float s2[2];
            row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, nb, lane, s2, s_grid);
            tail_scale<TG>(s2, sc);
            if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane];
        } else {
            int off[GRP_NC];
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
            float s[GRP_NC];
            row_dot_multi<TG, GRP_NC, false, STAGE_GRID>(wr, xq, off, n, nb, lane, s, s_grid);
            tail_scale<TG>(s, sc);
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c];
        }
    }
}

// TU: the up rows' type; a mixed layer's up rows read their grid from the device table (s_grid is the gate's)
template<int TG, bool STAGE_GRID, int TU = TG>
__device__ __forceinline__ void dm_gu_item(const uint8_t* blob, int e0, int e1, const int32_t* __restrict__ ent_tok,
                                           const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, int rb,
                                           float* __restrict__ gate, float* __restrict__ up, const uint32_t* s_grid,
                                           int warp, int lane) {
    const int row = rb * GU_ROWS + warp;
    if (row >= 2 * L.n_ff) return;
    if constexpr (TG != TU) {
        if (row >= L.n_ff) {
            dm_gu_row<TU, false>(blob + L.up_off + (size_t) (row - L.n_ff) * L.up_row, row, e0, e1, ent_tok, xq, L,
                                 gate, up, nullptr, lane, (unsigned long long) blob);
            return;
        }
    }
    // a uniform layer's gate and up rows are contiguous in the blob: row `row` is at row * gu_row
    dm_gu_row<TG, STAGE_GRID>(blob + (size_t) row * L.gu_row, row, e0, e1, ent_tok, xq, L, gate, up, s_grid, lane,
                              (unsigned long long) blob);
}

template<int TG>
__global__ void __launch_bounds__(256, 4) dm_glue_gu1_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                             float* __restrict__ gate, float* __restrict__ up,
                                                             block_q8_1* __restrict__ hq) {
    (void) hq;
    __shared__ int32_t s_ids[kDmCap], s_start[kDmCap + 1], s_tok[kDmCap];
    __shared__ unsigned long long s_ptr[kDmCap];
    __shared__ uint32_t s_tab[kDmGlueExperts];
    __shared__ int2 s_wtot[4];
    const int tid = threadIdx.x, n = a.n_tok * a.k;
    const bool lead = blockIdx.x == 0;
    if (!lead) pdl_trigger();
    const int nwork = (int) gridDim.x - (a.ring_on ? 1 : 0);
    // after a read that counts its progress the blocks start on its counts, not its end, and the last block of the
    // launch to finish (the ring's block among them) zeroes the counts
    const bool counted = a.ring_on && a.ring.pub_ctr != nullptr;
    auto finish = [&] {
        if (counted && tid == 0) {
            __threadfence();
            if (atomicInc(&g_dm_glue1_work[1], gridDim.x - 1) == gridDim.x - 1) {
                __threadfence();   // acquire every block's publication reads before resetting
                a.ring.pub_ctr[0] = 0u;
                a.ring.pub_ctr[1] = 0u;
                a.ring.pub_ctr[2] = 0u;
            }
        }
    };
    if (a.ring_on && blockIdx.x == 1) {   // the ring's block
        if (counted) {
            dm_glue_ring_pub(a.ring, a.xq, tid, (int32_t*) s_tab, false);
            finish();
            return;
        }
        if (tid < 32 && tid * 32 < a.n_expert)   // the layer's residency row into L2
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ring.res0 + tid * 32));
        pdl_wait();
        dm_glue_ring(a.ring, a.xq, tid);
        return;
    }
    const int wb = (int) blockIdx.x - (a.ring_on && blockIdx.x > 1 ? 1 : 0);   // the block's place among the workers
    unsigned lw_need = 0u, lw_have = 0u;
    if (tid == 0) dm_landed_read(a, lw_need, lw_have);
    for (int i = tid; i < a.n_expert; i += 256) s_tab[i] = 0u;
    if (tid == 0 && wb * 16 < a.n_expert)   // the layer's table into L2
        asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ptab + wb * 16));
    const int tok = tid / a.k, warp = tid >> 5, lane = tid & 31;
    if (counted) {   // xq and the ids are out once both counts are in
        if (tid == 0) {
            while (dm_ld_acquire(a.ring.pub_ctr) < a.ring.pub_target) __nanosleep(32);
            while (dm_ld_acquire(a.ring.pub_ctr + 1) == 0u) __nanosleep(32);
            dm_landed_wait(a, lw_need, lw_have);   // before the plan: no launch after this one reads a blob early
        }
        __syncthreads();
    } else {
        __syncthreads();
        pdl_wait();
        if (tid == 0) dm_landed_wait(a, lw_need, lw_have);
    }
    const int32_t e0 = tid < n ? __ldcg(a.ids + tid) : -1;
    const bool inr = e0 >= 0 && e0 < a.n_expert;
    const unsigned long long praw = inr ? a.ptab[e0] : 0ull;
    if (tid < n) s_ids[tid] = e0;
    const bool repeat = inr && (atomicOr(&s_tab[e0], 1u << tok) >> tok & 1u) != 0u;
    const int s_dup = __syncthreads_or(repeat);
    bool dup = false;
    if (s_dup != 0)
        for (int j = inr ? tok * a.k : tid; j < tid; ++j) dup |= s_ids[j] == e0;
    const bool valid = inr && praw != 0ull && !dup;
    const uint32_t bits = inr ? s_tab[e0] : 0u;
    const uint32_t low = bits & ((1u << tok) - 1u);
    const bool is_first = valid && low == 0u;
    const int gcnt = is_first ? __popc(bits) : 0;
    int cinc = gcnt;
    unsigned fb = 0u;
    if (warp < 4) {
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, cinc, d);
            if (lane >= d) cinc += v;
        }
        fb = __ballot_sync(0xffffffffu, is_first);
        if (lane == 31) s_wtot[warp] = make_int2(__popc(fb), cinc);
    }
    __syncthreads();
    int g0 = 0, e_off = 0, ng = 0, ne = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int2 t = s_wtot[w];
        if (w < warp) { g0 += t.x; e_off += t.y; }
        ng += t.x;
        ne += t.y;
    }
    if (is_first) {
        const int gi = g0 + __popc(fb & ((1u << lane) - 1u)), gs = e_off + cinc - gcnt;
        s_ptr[gi] = praw;
        s_start[gi] = gs;
        int r = 0;
        for (uint32_t m = bits; m != 0u; m &= m - 1u) s_tok[gs + r++] = __ffs(m) - 1;
        s_tab[e0] = bits | (uint32_t) gs << 16;
    }
    if (tid == 0) s_start[ng] = ne;
    __syncthreads();
    if (lead) {
        DmPlan* P = a.plan;
        if (valid) {
            const int pos = (int) (s_tab[e0] >> 16) + __popc(low);
            P->dst[pos] = tid;
            P->tok[pos] = tok;
        }
        if (tid < ng) P->ptr[tid] = s_ptr[tid];
        if (tid <= ng) P->start[tid] = s_start[tid];
        if (tid == 0) {
            P->counts[0] = ng;
            P->counts[1] = ne;
        }
        __threadfence();
        __syncthreads();
        pdl_trigger();
    }
    const int nx = (int) (2 * L.n_ff + GU_ROWS - 1) / GU_ROWS;
    const int items = nx * ng;   // one (row block, group) item each
    const auto* xq = (const block_q8_1*) a.xq;
    // the first item is the block's own, the rest are taken off the launch's counter as blocks free up.  Each
    // processed item takes exactly one ticket, including the final out-of-range lookahead, so the last ticket
    // wraps the queue to zero; an empty launch leaves it there
    __shared__ int s_next[2];
    int it = wb;
    for (int i = 0; it < items; ++i) {
        if (tid == 0) s_next[i & 1] = nwork + (int) atomicInc(&g_dm_glue1_work[0], (unsigned) items - 1u);
        const int bx = it % nx, g = it / nx;
        dm_gu_item<TG, false>((const uint8_t*) s_ptr[g], s_start[g], s_start[g + 1], s_tok, xq, L, bx, gate, up, nullptr,
                              warp, lane);
        __syncthreads();
        it = s_next[i & 1];
    }
    finish();
}

template<int TG> int dm_glue1_blocks() {
    static int b[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (b[dev] == 0) {
        int sms = 0, per = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, dm_glue_gu1_kernel<TG>, 256, 0) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        b[dev] = std::max(1, (sms - sms / 8) * per);   // as dm_glue_blocks: the side streams keep an eighth
    }
    return b[dev];
}

// rows per down work item: native_down_multi_kernel's block rows at n_ff == 640
template<int TD> __host__ __device__ constexpr int dm_down_rows() { return kDown40<TD> ? 32 : TD == 42 ? 16 : 8; }

// The SwiGLU product and its q8_1 blocks for entries [e0, e1) into shared memory (swiglu_q8_1_entries_kernel's values).
__device__ __forceinline__ void dm_swiglu_q8(const float* __restrict__ gate, const float* __restrict__ up, int e0,
                                             int e1, int n_ff, block_q8_1* s_hq, int tid) {
    const int nv = (e1 - e0) * n_ff;
    const size_t base = (size_t) e0 * n_ff;
    for (int i = tid; i < nv; i += kDmThreads) {   // n_ff is a multiple of 32: whole warps
        const float g = __ldcg(gate + base + i);   // written by other blocks of this launch
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), __ldcg(up + base + i));
        q8_1_store(h, s_hq, i);
    }
}

// native_down_multi_kernel's body (hb == 20) for block row `rb` of one group (`rows`: the address of its first row),
// from the group's q8_1 rows in s_hq
// (entry e at s_hq + (e - e0) * 20); row r of entry e lands in s_out[(e - e0) * ROWS + r - rb * R], R the item's
// rows (dm_down_rows) and ROWS the stride of s_out's entries.  `blob` is the expert's blob (expert_out_scale).
template<int TD>
__device__ __forceinline__ void dm_down_item(const uint8_t* rows, int e0, int e1, const block_q8_1* s_hq,
                                             const NativeExpertLayout& L, int rb, float* s_out, int tid, int ROWS,
                                             unsigned long long blob) {
    const int nb = (int) (L.n_ff / Fmt<TD>::qk);
    (void) nb;
    [[maybe_unused]] const float sc = expert_out_scale<TD>(blob, L, 2);
    if constexpr (kDown40<TD>) {   // K = 40 calls per row: 8 lanes a row
        const int rl = tid >> 3, r = rb * 32 + rl, t = tid & 7;
        if (r >= L.n_embd) return;
        const uint8_t* wr = rows + (size_t) rl * L.d_row;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e), b = (e - e0) * 20;
            if (n == 1) {
                const int off1[1] = { b };
                float s1[1];
                row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) s_out[(e - e0) * ROWS + rl] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { b, b + 20 };
                float s2[2];
                row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                tail_scale<TD>(s2, sc);
                if (t < 2) s_out[(e - e0 + t) * ROWS + rl] = s2[t];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = b + min(c, n - 1) * 20;
                float s[GRP_NC];
                row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) s_out[(e - e0 + c) * ROWS + rl] = s[c];
            }
        }
    } else if constexpr (TD == 42) {
        const int rl = tid >> 4, r = rb * 16 + rl, t = tid & 15;
        if (r >= L.n_embd) return;
        const uint8_t* wr = rows + (size_t) rl * L.d_row;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e), b = (e - e0) * 20;
            if (n == 1) {
                const int off1[1] = { b };
                float s1[1];
                row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) s_out[(e - e0) * ROWS + rl] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { b, b + 20 };
                float s2[2];
                row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                tail_scale<TD>(s2, sc);
                if (t < 2) s_out[(e - e0 + t) * ROWS + rl] = s2[t];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = b + min(c, n - 1) * 20;
                float s[GRP_NC];
                row_dot_20_sub16<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) s_out[(e - e0 + c) * ROWS + rl] = s[c];
            }
        }
    } else {
        const int warp = tid >> 5, lane = tid & 31, r = rb * 8 + warp;
        if (r >= L.n_embd) return;
        const uint8_t* wr = rows + (size_t) warp * L.d_row;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e), b = (e - e0) * 20;
            if (n == 1) {
                const int off1[1] = { b };
                float s1[1];
                row_dot_multi<TD, 1, true>(wr, s_hq, off1, 1, nb, lane, s1);
                tail_scale<TD>(s1, sc);
                if (lane == 0) s_out[(e - e0) * ROWS + warp] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { b, b + 20 };
                float s2[2];
                row_dot_multi<TD, 2, true>(wr, s_hq, off2, 2, nb, lane, s2);
                tail_scale<TD>(s2, sc);
                if (lane < 2) s_out[(e - e0 + lane) * ROWS + warp] = s2[lane];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = b + min(c, n - 1) * 20;
                float s[GRP_NC];
                row_dot_multi<TD, GRP_NC>(wr, s_hq, off, n, nb, lane, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) s_out[(e - e0 + c) * ROWS + warp] = s[c];
            }
        }
    }
}

constexpr int kDmMaxEnt = kVerifyMaxT;   // entries of one group: at most one per token

// the expert formats the device-planned tail covers: (gate/up, down) pairs, then the mixed gate/up layers (GU_MIX) as
// (gate, up, down)
#define DM_GU_FMTS(X) X(16) X(17) X(18) X(21) X(22) X(23) X(29) X(42) X(40) X(12) X(13) X(14) X(8)
#define DM_D_FMTS(X) X(20) X(42) X(40) X(7) X(6) X(8)
#define DM_PAIRS(X) \
    X(16, 20) X(17, 20) X(18, 20) X(21, 20) X(22, 20) X(23, 20) X(29, 20) X(42, 20) \
    X(16, 42) X(17, 42) X(18, 42) X(21, 42) X(22, 42) X(23, 42) X(29, 42) X(42, 42) \
    X(16, 6) X(17, 6) X(18, 6) X(21, 6) X(22, 6) X(23, 6) X(29, 6) X(42, 6) \
    X(22, 7) X(18, 7) X(21, 7) \
    X(40, 40) X(12, 7) X(12, 8) X(13, 8) X(14, 8) X(8, 8) X(21, 8) X(23, 8)   // IQ3_S / IQ4_XS gate/up, Q8_0 down
#define DM_MIX(X) X(22, 16, 42)

}  // namespace
}  // namespace basalt::kernels
