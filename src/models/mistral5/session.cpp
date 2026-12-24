// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows and session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/options.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mxp = basalt::prefill::mxfp8;

namespace {

// What cudaMalloc takes for `bytes` (its granules).
uint64_t malloc_bytes(uint64_t bytes) {
    constexpr uint64_t kPage = 2ull << 20, kSmall = 512;
    return bytes > (1ull << 20) ? (bytes + kPage - 1) / kPage * kPage : (bytes + kSmall - 1) / kSmall * kSmall;
}

int64_t proj_width(const Geometry& g) {
    return std::max<int64_t>((int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim);
}

// The widest input or output of an MXFP8 product or the ReLU^2 between two: the dense MLP's, the experts', the
// attention's, the MTP's input.
int64_t wide_width(const Geometry& g) {
    return std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
}

// The forward's scratch of `R` rows through `a` (bytes -> pointer), its routed experts' of `moe_R` rows. `context`: the
// keys an attention row reads at most.
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int moe_R, int64_t context, int64_t score_cap, A&& a) {
    const int64_t E = g.n_embd, P = (int64_t) moe_R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    w.xa = f(R * E), w.xr = f(R * E), w.xf = f(R * E), w.upd = f(R * E), w.routed = f(R * E), w.hn = f(R * E);
    w.conv = f((int64_t) R * g.gdp.conv_cols()), w.ab = f((int64_t) R * g.gdp.heads * (1 + g.gdp.n));
    w.proj = f(R * proj_width(g));
    w.go = f((int64_t) R * g.gdp.out_cols()), w.gn = f((int64_t) R * g.gdp.out_cols());
    w.xln = f(R * E), w.iq = f((int64_t) R * g.idx_heads * g.idx_dim), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = f((int64_t) R * g.idx_heads * g.idx_dim), w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = f((int64_t) R * g.n_head * g.head_dim);
    const int64_t wide = wide_width(g);
    w.ffh = f(R * wide);
    w.xb = f(R * E);
    w.xq = a(mxp::act_bytes(R, wide));
    w.rlog = f((int64_t) R * g.n_expert), w.rw = f(P), w.lat = f((int64_t) R * LT), w.latn = f((int64_t) R * LT);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.ex_ids = (int32_t*) a((size_t) P * 4);
    w.ex_bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    w.ex_tok = (int32_t*) a((size_t) P * 4), w.ex_dst = (int32_t*) a((size_t) P * 4), w.ex_exp = (int32_t*) a((size_t) P * 4);
    w.ex_blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    w.ex_sort = a(bk::moe_sort_scratch((int) P, g.n_expert));
    w.ex_xq = a(mxp::act_bytes(moe_R, LT)), w.ex_hq = a(mxp::act_bytes(P, F));
    w.ex_h = f(P * F);
    w.ex_rows = f(P * LT);
    w.score_cap = score_cap;
    w.pass = R;
    w.scores = f(w.score_cap);
    w.sel = (int32_t*) a((size_t) w.pass * g.top_k * 4);
    w.attn_scr = a(attn_scratch_bytes(w.pass, g.n_head, g.top_k, context));
    w.io = (int32_t*) a((size_t) 2 * R * 4);
}

// A session's own buffers beside its window scratch: the caches, the DeltaProduct states and records, the logits.
struct Own {
    std::vector<SdsaCache> caches;
    SdsaCache mtp;
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *lp = nullptr, *tap = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
    int32_t *bounds = nullptr, *blk = nullptr;
    float *bias = nullptr, *redraw_bias = nullptr;
};

// (the attention rows of the positions from card_rows on and the indexer's keys are the session's arenas': fit)
template <class A>
void lay_own(Own& o, const Geometry& g, int64_t context, int64_t card_rows, KvFmt kv, bool mtp, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int ng = g.gdp_layers(), ns = g.sdsa_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    o.caches.assign((size_t) ns, SdsaCache{});
    const auto cache = [&](SdsaCache& c, KvFmt fmt) {
        c.fmt = fmt;
        c.kv = (uint8_t*) a((size_t) card_rows * kv_row_bytes(fmt));
        if (card_rows < context) c.card_rows = card_rows;
    };
    for (SdsaCache& c : o.caches) cache(c, kv);
    if (mtp) cache(o.mtp, KvFmt::Bf16);
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * kRows * cc), o.rec_conv = f((int64_t) ng * kRows * cc), o.rec_ab = f((int64_t) ng * kRows * ab);
    o.logits = f((int64_t) kRows * g.n_vocab);
    o.lp = f((int64_t) bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (int64_t) kRows * bk::kLogprobStride);
    o.tap = f(kRows * E), o.h_last = f(E);
    o.pick = (int32_t*) a(4 * 64);   // the picks [0, 16), a redraw's at 24, the logprobs' picks [32, 48)
    o.bounds = (int32_t*) a((size_t) 2 * (kRows + 1) * 4), o.blk = (int32_t*) a((size_t) 2 * (kRows + 1) * 4);
    o.bias = f(g.n_vocab), o.redraw_bias = f(g.n_vocab);
}

// The MTP chain's own scratch (one row).
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a) {
    lay_work(d.w, g, 1, 1, context, context, a);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = f(E), d.cat = f(2 * E), d.x = f(E), d.res = f(E), d.logits = f(g.n_vocab);
    d.lp = f((int64_t) kMaxDrafts * bk::kLogprobStride), d.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);   // positions [kMaxDrafts], the anchor, the drafts [kMaxDrafts]
}

// A chunk's attention scores take at most this many floats: its rows go in passes of that many keys' rows.
constexpr int64_t kChunkScores = 32ll << 20;

// The caches' backing grows in steps of kFitStep positions, kFitHead of them past the conversation's end at least: more
// than a window and its drafts reach.
constexpr int64_t kFitStep = 65536, kFitHead = 1024;

}  // namespace

void lay_chunk_work(Work& w, const Geometry& g, int R, int64_t context, const std::function<void*(size_t)>& a) {
    lay_work(w, g, R, kRows, context, std::min<int64_t>((int64_t) R * context, std::max<int64_t>(kChunkScores, context)), a);
}

uint64_t session_bytes(const Geometry& g, int64_t context, int64_t card_rows, KvFmt kv, bool mtp) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, kRows, kRows, context, kRows * context, count);
    Own o;
    lay_own(o, g, context, card_rows, kv, mtp, count);
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    for (int i = 0; i < g.sdsa_layers() + (mtp ? 1 : 0); ++i) count((size_t) context * kIdxRowBytes);   // the indexer's keys
    return sum + (128ull << 20);   // and the graphs
}

Session::Session(Mistral5Model& m) : m_(m), g_(m.geo()) {}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    prompt_.reset();
    for (Snap& sn : snaps_)
        if (sn.host) cudaFreeHost(sn.host);
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    if (stream_) cudaStreamDestroy(stream_);
}

void* Session::alloc(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    bufs_.push_back(p);
    return p;
}

bool Session::work_init(Work& w, int R, std::string& err) {
    bool ok = true;
    lay_work(w, g_, R, R, m_.context(), (int64_t) R * m_.context(), [&](size_t b) { return alloc(b, ok); });
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
    }
    return ok;
}

bool Session::init(std::string& err) {
    // the MXFP8 products' widths fit the scratch
    const int64_t wide = wide_width(g_);
    for (const BlockWeights& b : m_.blocks())
        if (b.moe.layer >= 0 && (b.moe.sh_up.rows > wide || b.moe.sh_up.rows % 128)) {
            err = "the shared expert's width does not fit the scratch";
            return false;
        }
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    if (!work_init(w_, kRows, err)) return false;
    bool ok = true;
    const auto a = [&](size_t b) { return alloc(b, ok); };
    Own o;
    lay_own(o, g_, m_.context(), m_.kv_card_rows(), m_.kv_fmt(), m_.mtp() != nullptr, a);
    if (m_.mtp()) lay_drafts(ds_, g_, m_.context(), a);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session's caches";
        return false;
    }
    caches_ = o.caches;
    mtp_cache_ = o.mtp;
    if (m_.kv_card_rows() < m_.context()) {   // the other positions' rows in RAM, backed as the conversation grows
        std::vector<uint64_t> row;
        for (const SdsaCache& c : caches_) row.push_back(kv_row_bytes(c.fmt));
        if (m_.mtp()) row.push_back(kv_row_bytes(mtp_cache_.fmt));
        if (!host_kv_.open(row, m_.context() - m_.kv_card_rows(), 1, err, {}, core::vmm::Backing::Host)) return false;
        host_kv_.set_extent_cells(kFitStep);
        for (size_t i = 0; i < caches_.size(); ++i) caches_[i].kv_host = host_kv_.array(i);
        if (m_.mtp()) mtp_cache_.kv_host = host_kv_.array(caches_.size());
    }
    {   // the indexer's keys, scored whole by every query: on the card, backed with them
        std::vector<uint64_t> row(caches_.size() + (m_.mtp() ? 1 : 0), kIdxRowBytes);
        if (!idx_.open(row, m_.context(), 1, err)) return false;
        idx_.set_extent_cells(kFitStep);
        for (size_t i = 0; i < caches_.size(); ++i) caches_[i].idx = idx_.array(i);
        if (m_.mtp()) mtp_cache_.idx = idx_.array(caches_.size());
    }
    if (const model::Result f = fit(0, true); !f.ok()) {
        err = f.message;
        return false;
    }
    gs_ = o.gs, gs_win_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_conv_ = o.rec_conv, rec_ab_ = o.rec_ab;
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    logits_ = o.logits, lp_ = o.lp, tap_ = o.tap, h_last_ = o.h_last, pick_ = o.pick;
    dense_bounds_ = o.bounds, dense_blk_ = o.blk;
    d_bias_ = o.bias, d_redraw_bias_ = o.redraw_bias;
    {   // a dense product of r rows: one "expert" of rows [0, r), its 128-row blocks [0, ceil(r / 128))
        std::vector<int32_t> b((size_t) 2 * (kRows + 1)), k((size_t) 2 * (kRows + 1));
        for (int r = 0; r <= kRows; ++r) {
            b[(size_t) 2 * r] = 0, b[(size_t) 2 * r + 1] = r;
            k[(size_t) 2 * r] = 0, k[(size_t) 2 * r + 1] = (r + mxp::kBlockTokens - 1) / mxp::kBlockTokens;
        }
        cudaMemcpyAsync(dense_bounds_, b.data(), b.size() * 4, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(dense_blk_, k.data(), k.size() * 4, cudaMemcpyHostToDevice, stream_);
        cudaStreamSynchronize(stream_);
    }
    // every cache zeroed once (the arenas' as they are backed): a key the indexer scores is always written before it is
    // read, the zeros keep a stray read finite
    for (const SdsaCache& c : caches_) cudaMemsetAsync(c.kv, 0, (size_t) m_.kv_card_rows() * kv_row_bytes(c.fmt), stream_);
    if (mtp_cache_.kv) cudaMemsetAsync(mtp_cache_.kv, 0, (size_t) m_.kv_card_rows() * kv_row_bytes(KvFmt::Bf16), stream_);
    cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
    cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 2 * kRows * 4 + 64 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 2 * kRows;
    if (m_.mtp()) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    // The prompt path: chunks as wide as --prefill-chunk, else 512 rows (a layer-major read waits on the pack's reads,
    // not on the chunk's width: the VRAM tier takes the rest). Its layer of experts is the VRAM tier's last n_expert
    // slots, lent for each read. Its other buffers are its own where the card has room for them; else they are packed
    // into the head's memory, idle through a read (its last block ends at the final norm), and the head is read back
    // from the pack before the next window's logits.
    const Options& opt = static_cast<const Options&>(m_.options());
    const uint64_t reserve = (uint64_t) std::max(opt.vram_reserve_mib, 0) << 20;   // the graphs, cuBLAS
    const uint64_t layer = (uint64_t) g_.n_expert * ((kernels::cpu::expert_layout().blob_bytes(0) + 255) / 256 * 256);
    // what the indexer's keys of the whole context take past the first step: the tier has it until a conversation needs it
    const uint64_t idx_rest = idx_.grow_bytes(m_.context());
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    if (opt.prefill_chunk != 0) {
        const int rows = opt.prefill_chunk > 0 ? (opt.prefill_chunk + 127) / 128 * 128 : 512;
        const int64_t group = opt.prefill_layer_major > 0 ? opt.prefill_layer_major : rows;
        const PromptPath::Bytes pb = PromptPath::card_bytes(m_, rows, group);
        // (+ the staged share's slots: open_card reserves them from the same room, and the prompt layer's room
        // is counted before either, so a prompt kept here keeps its loan with staging in place)
        // (in the head's memory the path holds nothing beside its layer of slots: the tier keeps every slot for decode)
        const uint64_t beside = layer + reserve + m_.experts()->stage_bytes() + idx_rest;
        const bool own = pb.own + PromptPath::kSpare + beside <= free_b;
        if (own || (pb.packed <= m_.head_bytes() && beside <= free_b)) {
            prompt_ = std::make_unique<PromptPath>(m_);
            if (!prompt_->init(rows, group, own ? nullptr : m_.head_memory(), own ? 0 : m_.head_bytes(), err)) return false;
            basalt::log::info("basalt mistral5", "prompts: chunks of %d rows (%.0f MiB%s), layer by layer in groups of up to "
                              "%lld rows", rows, (double) (own ? pb.own : pb.packed) / 1048576.0,
                              own ? "" : " in the head's memory through a read, the head read back after it",
                              (long long) prompt_->group());
        } else {
            basalt::log::warn("basalt mistral5", "no room on the card for prompt chunks and a layer of experts (%.0f MiB of "
                              "chunk buffers, %.0f MiB beside them, %.0f MiB free, the head %.0f MiB): prompts read in "
                              "windows", (double) pb.packed / 1048576.0, (double) beside / 1048576.0,
                              (double) free_b / 1048576.0, (double) m_.head_bytes() / 1048576.0);
        }
        cudaMemGetInfo(&free_b, &total_b);
    }
    // the VRAM expert tier in what is left; its last slots go to the indexer's keys as they grow (fit)
    tier_room_ = free_b > reserve ? free_b - reserve : 0;
    tier_idx_ = idx_.mapped_bytes();
    if (!m_.experts()->open_card(tier_room_, idx_rest, err)) return false;
    if (prompt_ && m_.experts()->least_slots() < g_.n_expert) {
        prompt_.reset();
        basalt::log::warn("basalt mistral5", "the VRAM tier holds less than a layer of experts: prompts read in windows");
    }
    return true;
}

int64_t Session::cells_for(int64_t pos) const {
    return std::min<int64_t>(m_.context(), (pos + kFitHead + kFitStep - 1) / kFitStep * kFitStep);
}

// The positions from `pos` on that a window starting there may cover: every one of them runs at the backing, so at the
// expert placement, of its own position, however the windows before were cut.
int Session::window_room(int64_t pos) const {
    const int64_t cells = cells_for(pos);
    return cells >= m_.context() ? INT32_MAX : (int) std::min<int64_t>(cells - kFitHead - pos + 1, INT32_MAX);
}

// The caches backed for a conversation at `pos` (cells_for); `shrink` false: what is backed past it stays. The indexer's
// keys and the VRAM expert tier share one room, split by the positions backed and nothing else: the same conversation
// finds the same experts on the card. No room to grow is Refused: what the conversation had stays backed and it stands
// (when the way back fails too, the tier may stay smaller until the next resize). A shrink that failed part way is an
// Error: what it left backed is less than `cells_`, so no later window may run on it.
model::Result Session::fit(int64_t pos, bool shrink) {
    const int64_t want = cells_for(pos), had = cells_;
    if (want == had || (want < had && !shrink)) return {};
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const auto rows = [&](int64_t cells) {
        return host_kv_.valid() ? std::max<int64_t>(0, cells - m_.kv_card_rows()) : 0;
    };
    const auto tier = [&](int64_t cells, std::string& e) {   // (no tier yet: the first step, before it opens)
        const uint64_t idx = idx_.bytes_for(cells) - std::min(tier_idx_, idx_.bytes_for(cells));
        return tier_room_ == 0 || m_.experts()->fit_card(tier_room_ - std::min(tier_room_, idx), e);
    };
    bool ok;
    if (want > had) {
        ok = (!host_kv_.valid() || host_kv_.map(rows(want), err)) && tier(want, err) && idx_.map(want, err);
        if (!ok) {
            std::string e;
            (void) (idx_.unmap(had, e) && tier(had, e));
            if (host_kv_.valid()) (void) host_kv_.unmap(rows(had), e);
        }
    } else {
        ok = idx_.unmap(want, err) && tier(want, err) && (!host_kv_.valid() || host_kv_.unmap(rows(want), err));
    }
    if (!ok)
        return {want > had ? model::Status::Refused : model::Status::Error,
                "mistral5: room for " + std::to_string((long long) want) + " positions: " + err};
    cells_ = want;
    if (had > 0)
        basalt::log::info("basalt mistral5", "caches backed for %lld positions (%lld before) in %.0f ms: %.2f GiB of rows in "
                          "RAM, %.0f MiB of indexer keys, %lld expert slots", (long long) want, (long long) had,
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                          (double) host_kv_.mapped_bytes() / 1073741824.0, (double) idx_.mapped_bytes() / 1048576.0,
                          (long long) m_.experts()->card_slots());
    return {};
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

// The head back on the card before a window reads it, after a read or a checkpoint's copy had its memory.
bool Session::head_back(std::string& err) {
    if (!m_.head_lent()) return true;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the read before failed";
        return false;
    }
    return m_.head_ready(err);
}

// The last window's first `kept` rows (its position says how many) into the kept DeltaProduct states, and the MTP
// block's caches of the positions whose next token is now known.
bool Session::settle(int64_t pos, std::string& err) {
    if (pos == 0) {   // a new conversation
        win_rows_ = 0;
        win_pos_ = 0;
        mtp_next_ = 0;
        cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
        cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    if (n == win_rows_) {
        cudaMemcpyAsync(gs_, gs_win_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
    } else {
        for (const BlockWeights& b : m_.blocks())
            if (b.b.kind == Kind::Gdp)
                gdp_scan(rec_conv_ + (size_t) b.state * kRows * cc, rec_ab_ + (size_t) b.state * kRows * abw, abw,
                         gs_ + (size_t) b.state * sf, gs_ + (size_t) b.state * sf, n, gs, nullptr, stream_);
    }
    gdp_conv_commit(rec_in_, cc, (int64_t) kRows * cc, gconv_, g_.gdp_layers(), n, gs, stream_);
    if (m_.mtp()) {
        // the rows whose next token is known: the row before the window (h_last_) and the kept rows but the last
        const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
        if (from < to) {
            std::vector<int32_t> next;
            for (int64_t i = from; i < to; ++i) next.push_back(win_tok_[(size_t) (i + 1 - win_pos_)]);
            const float* h = tap_ + (size_t) (from - win_pos_) * g_.n_embd;
            if (from == win_pos_ - 1) {   // the row before the window first: its state is h_last_
                if (!mtp_history(ds_.w, from, 1, next.data(), h_last_, err)) return false;
                if (to - from > 1 && !mtp_history(w_, from + 1, (int) (to - from - 1), next.data() + 1, tap_, err)) return false;
            } else if (!mtp_history(w_, from, (int) (to - from), next.data(), h, err)) {
                return false;
            }
        }
        cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        mtp_next_ = to;
    }
    win_pos_ = pos;
    win_rows_ = 0;
    return true;
}

size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    return gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    // a stop of the read just through: its copy, back on the card in the prompt path's idle scores (the checkpoint's
    // saver copies device regions; checkpoint_at lets the save before land first)
    if (save && !(win_rows_ == 0 && pos == win_pos_))
        for (const Snap& sn : snaps_) {
            if (sn.at != pos) continue;
            const size_t bytes = running_bytes();
            Work& pw = prompt_->work();
            if ((size_t) pw.score_cap * 4 < bytes) return {model::Status::Error, "mistral5: no room to stage a checkpoint"};
            prompt_->hold();
            float* d = pw.scores;
            cudaMemcpyAsync(d, sn.host, bytes, cudaMemcpyHostToDevice, stream_);
            const size_t gb = gs_floats_ * 4, cb = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
            s = core::RunningState{};
            s.stream = stream_;
            s.regions.push_back({d, gb});
            s.regions.push_back({(uint8_t*) d + gb, cb});
            if (m_.mtp()) s.regions.push_back({(uint8_t*) d + gb + cb, (size_t) g_.n_embd * 4});
            return {};
        }
    if (save) {
        std::string err;
        if (stale_) return stale();
        if (!settle(pos, err)) return {model::Status::Error, "mistral5: a checkpoint: " + err};
        if (pos > 0 && m_.mtp() && mtp_next_ != pos - 1)
            return {model::Status::Error, "mistral5: a checkpoint: the drafter's state is not at the position"};
    }
    s = core::RunningState{};
    s.stream = stream_;
    s.regions.push_back({gs_, gs_floats_ * 4});
    s.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) s.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    return {};
}

model::Result Session::running_restored(int64_t pos) {
    for (Snap& sn : snaps_) sn.at = -1;
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = pos > 0 ? pos - 1 : 0;
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
