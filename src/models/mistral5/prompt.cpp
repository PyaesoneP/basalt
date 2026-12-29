// src/models/mistral5/prompt.cpp - see prompt.hpp.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/file_expert_source.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/stager.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mxp = basalt::prefill::mxfp8;

namespace {

uint64_t max_blob(const Mistral5Model& m) {
    uint64_t b = 0;
    for (size_t l = 0; l < m.pack().experts.size(); ++l) b = std::max<uint64_t>(b, kernels::cpu::expert_layout().blob_bytes((int64_t) l));
    return (b + 255) / 256 * 256;
}

int64_t xb_width(const Geometry& g) { return std::max<int64_t>({(int64_t) g.n_embd, g.n_latent, g.gdp.out_cols()}); }

}  // namespace

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    for (cudaStream_t s : {copy_, in_, out_})
        if (s) cudaStreamSynchronize(s);
    stager_.reset();
    for (cudaEvent_t e : {in_done_[0], in_done_[1], out_done_[0], out_done_[1], computed_[0], computed_[1], gio_ev_, layer_done_})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : copied_)
        if (e) cudaEventDestroy(e);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    for (cudaStream_t s : {copy_, in_, out_})
        if (s) cudaStreamDestroy(s);
    for (void* p : bufs_) cudaFree(p);
    if (gio_h_) cudaFreeHost(gio_h_);
    if (rows_h_ && !rows_ram_.valid()) m_.experts()->source().return_lent();
}

namespace {
uint64_t kv_stage_bytes(const Mistral5Model& m) {
    return m.kv_card_rows() < m.context() ? (uint64_t) m.context() * kv_row_bytes(m.kv_fmt()) : 0;
}
}  // namespace

template <class A>
void PromptPath::lay(int rows, int chunks, A&& a) {
    const Geometry& g = m_.geo();
    lay_chunk_work(*w_, g, rows, m_.context(), a);
    sbuf_[0] = w_->streams;
    sbuf_[1] = (float*) a((size_t) rows * kStreams * g.n_embd * 4);
    xb_ = (uint16_t*) a((size_t) rows * xb_width(g) * 2);
    bounds_ = (int32_t*) a((size_t) chunks * 8);
    blk1_ = (int32_t*) a((size_t) chunks * 8);
    gio_ = (int32_t*) a((size_t) chunks * 2 * rows * 4);
    if (const uint64_t kb = kv_stage_bytes(m_)) kv_stage_ = (uint8_t*) a(kb);
    tab_ = (unsigned long long*) a((size_t) g.n_expert * 8);
    // the routed experts by runs of chunks
    const int64_t k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, NE = g.n_expert;
    run_chunks_ = std::max(1, std::min(chunks, kRunRows / rows));
    const int runs = (chunks + run_chunks_ - 1) / run_chunks_;
    const int64_t RR = (int64_t) run_chunks_ * rows, P = RR * k;
    lat_stride_ = (mxp::act_bytes(RR, LT) + 255) / 256 * 256;
    for (Stash& st : stash_) {
        st.ids = (int32_t*) a((size_t) chunks * rows * k * 4);
        st.rw = (float*) a((size_t) chunks * rows * k * 4);
        st.latq = (uint8_t*) a((size_t) runs * lat_stride_);
    }
    ex_bounds_ = (int32_t*) a((size_t) (NE + 1) * 4);
    ex_tok_ = (int32_t*) a((size_t) P * 4), ex_dst_ = (int32_t*) a((size_t) P * 4), ex_exp_ = (int32_t*) a((size_t) P * 4);
    ex_sort_ = a(bk::moe_sort_scratch((int) P, (int) NE));
    pairs_ = (float*) a((size_t) P * LT * 4);
    pc_bounds_ = (int32_t*) a((size_t) (NE + 1) * 4), pc_blk_ = (int32_t*) a((size_t) (NE + 1) * 4);
    pc_h_ = (float*) a((size_t) kPiece * F * 4);
    pc_hq_ = a(mxp::act_bytes(kPiece, F));
}

PromptPath::Bytes PromptPath::card_bytes(const Mistral5Model& m, int rows, int64_t group) {
    Bytes b;
    alignas(256) static uint8_t mark[256];
    PromptPath p(const_cast<Mistral5Model&>(m));
    p.lay(rows, (int) (std::max<int64_t>(rows, group / rows * rows) / rows), [&](size_t n) -> void* {
        n = std::max<size_t>(n, 16);
        b.own += n > (1u << 20) ? (n + (2u << 20) - 1) / (2u << 20) * (2u << 20) : (n + 511) / 512 * 512;   // cudaMalloc's granules
        b.packed += (n + 255) / 256 * 256;
        return mark;
    });
    return b;
}

bool PromptPath::init(int rows, int64_t group, uint8_t* region, uint64_t region_bytes, std::string& err) {
    const Geometry& g = m_.geo();
    rows_ = rows;
    group_ = std::max<int64_t>(rows, group / rows * rows);
    const int chunks = (int) (group_ / rows_);
    const int E = g.n_embd;
    bool ok = true;
    uint64_t used = 0;
    in_head_ = region != nullptr;
    lay(rows, chunks, [&](size_t b) -> void* {
        b = std::max<size_t>(b, 16);
        if (!ok) return nullptr;
        if (region) {   // packed into the head's memory, which holds the head until a read lends it
            if (used + b > region_bytes) {
                ok = false;
                return nullptr;
            }
            void* p = region + used;
            used += (b + 255) / 256 * 256;
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, b) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs_.push_back(p);
        return p;
    });
    slot_bytes_ = max_blob(m_);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for prompt chunks of " + std::to_string(rows) + " rows and a layer of experts";
        return false;
    }
    if (cudaHostAlloc((void**) &gio_h_, (size_t) chunks * (2 * rows + 4) * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the prompt's staging";
        return false;
    }
    b_h_ = gio_h_ + (size_t) chunks * 2 * rows;
    // the group's rows: the file source's lendable segment when it has one that large, else RAM of their own, backed for
    // each read's rows
    const uint64_t row = (uint64_t) kStreams * E * 4;
    rows_h_ = (float*) m_.experts()->source().lend((uint64_t) group_ * row);
    if (!rows_h_) {
        if (!rows_ram_.open({row}, group_, 1, err, {}, core::vmm::Backing::Host) || !back_rows(0, 0, err)) return false;
        rows_h_ = (float*) rows_ram_.array(0);
    }
    if (cublasCreate((cublasHandle_t*) &blas_) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot start cuBLAS";
        return false;
    }
    for (cudaStream_t* s : {&copy_, &in_, &out_})
        if (cudaStreamCreateWithFlags(s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cannot create a copy stream";
            return false;
        }
    copied_.assign((size_t) ((g.n_expert + kGroup - 1) / kGroup), nullptr);
    std::vector<cudaEvent_t*> evs = {&in_done_[0], &in_done_[1], &out_done_[0], &out_done_[1], &computed_[0], &computed_[1],
                                     &gio_ev_, &layer_done_};
    for (cudaEvent_t& e : copied_) evs.push_back(&e);
    for (cudaEvent_t* e : evs)
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    stager_ = std::make_unique<prefill::Stager>();
    stager_->kRing = kStagerRing;
    if (!stager_->init(slot_bytes_, 8)) {
        err = "cannot start the expert stager";
        return false;
    }
    return true;
}

bool PromptPath::back_rows(int64_t n, size_t stops, std::string& err) {
    if (rows_h_ && !rows_ram_.valid()) return true;
    // (a chunk holds a whole chunk's room however few rows it has: one short chunk before each stop and the read's end)
    const int64_t room = (n / rows_ + (int64_t) stops + 1) * rows_;
    const int64_t keep = std::min(kKeepRows, group_), want = std::min(std::max(room, keep), group_);
    // (the kept rows are a mapping of their own, so the rest can go back)
    if (rows_ram_.map(keep, err) && rows_ram_.map(want, err)) return true;
    std::string e;
    (void) rows_ram_.unmap(keep, e);
    err = "cannot pin " + std::to_string((uint64_t) want * kStreams * m_.geo().n_embd * 4 >> 20) +
          " MiB of RAM for the prompt's rows (lower --prefill-layer-major): " + err;
    return false;
}

bool PromptPath::begin_read(cudaStream_t st, std::string& err) {
    hold();
    slots_ = m_.experts()->lend(st, err);
    if (slots_.size() != (size_t) m_.geo().n_expert) {
        if (err.empty()) err = "the VRAM tier lent no layer of slots";
        return false;
    }
    layer_ = -1;
    return cudaMemcpyAsync(tab_, slots_.data(), slots_.size() * 8, cudaMemcpyHostToDevice, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;   // (slots_ is pageable)
}

bool PromptPath::end_read(cudaStream_t st, std::string& err) {
    stager_start(-1);
    cudaStreamWaitEvent(st, layer_done_, 0);
    slots_.clear();
    std::string e;
    const bool back = !rows_ram_.valid() || rows_ram_.unmap(std::min(kKeepRows, group_), e);   // (waits for the card)
    if (!m_.experts()->give_back(st, err)) return false;
    if (!back) err = "the prompt's rows: " + e;
    return back;
}

void PromptPath::stager_start(int l) {
    stager_->finish();
    stager_layer_ = l;
    if (l < 0) return;
    core::FileExpertSource& src = m_.experts()->source();
    const uint64_t bb = kernels::cpu::expert_layout().blob_bytes(l);
    std::vector<prefill::Stager::Job> js;
    js.reserve((size_t) m_.geo().n_expert);
    // the stager's readers read a file-backed blob themselves (blob() would read it first, through the application
    // cache when there is one), unbuffered from the drive - unless the OS file cache holds half of it or more: then
    // its missing pages are asked of the drive at once (their runs alone, all the layer's together) and the stager
    // copies it from the mapping, waiting only on those; a blob held in RAM is copied from there too. The OS file
    // cache holds pages, not experts: most of its experts are partly there.
    for (int e = 0; e < m_.geo().n_expert; ++e) {
        int fd = -1;
        uint64_t off = 0;
        const bool file = src.file_extent(l, e, fd, off);
        const uint8_t* b = file ? src.mapped_blob(l, e) : src.blob(l, e);
        prefill::Stager::Job j = prefill::make_job(src, l, e, b, bb);
        if (file && b != nullptr) {
            const platform::CachedPages c = platform::cached_pages(b, bb, resident_);
            if (c.cached * 2 >= c.pages) {
                platform::prefetch_missing(b, resident_);
                missing_ += (int64_t) (c.pages - c.cached);
                j.fd = -1, j.off = 0;   // the mapping's bytes, from RAM
                ++cached_;
            }
        }
        js.push_back(j);
    }
    stager_->start(std::move(js));
}

void PromptPath::group_begin(const int32_t* tokens, const std::vector<int>& lens, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(gio_ev_);   // the last group's io is on the card
    const int chunks = (int) lens.size();
    for (int c = 0, off = 0; c < chunks; off += lens[(size_t) c], ++c) {
        const int r = lens[(size_t) c];
        int32_t* io = gio_h_ + (size_t) c * 2 * rows_;
        for (int i = 0; i < r; ++i) {
            io[i] = tokens[(size_t) off + i];
            io[rows_ + i] = (int32_t) (pos0 + off + i);
        }
        int32_t* b = b_h_ + (size_t) c * 4;
        b[0] = 0, b[1] = r, b[2] = 0, b[3] = (r + mxp::kBlockTokens - 1) / mxp::kBlockTokens;
    }
    cudaMemcpyAsync(gio_, gio_h_, (size_t) chunks * 2 * rows_ * 4, cudaMemcpyHostToDevice, st);
    // bounds_ and blk1_ interleave as [chunk][2]: b_h_ holds [chunk][4] = bounds then blocks
    for (int c = 0; c < chunks; ++c) {
        cudaMemcpyAsync(bounds_ + 2 * c, b_h_ + (size_t) c * 4, 8, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(blk1_ + 2 * c, b_h_ + (size_t) c * 4 + 2, 8, cudaMemcpyHostToDevice, st);
    }
    cudaEventRecord(gio_ev_, st);
}

void PromptPath::chunk_begin(int c, int rows, cudaStream_t st) {
    (void) rows;
    (void) st;
    cur_ = c;
    w_->io = gio_ + (size_t) c * 2 * rows_;
    w_->streams = sbuf_[c & 1];
}

void PromptPath::stage_tokens(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(gio_ev_);   // the group's io is on the card: the chunk's pinned region is free
    int32_t* io = gio_h_ + (size_t) cur_ * 2 * rows_;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[rows_ + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w_->io, io, (size_t) 2 * rows_ * 4, cudaMemcpyHostToDevice, st);
}

void PromptPath::rows_in(int c, int rows, cudaStream_t st) {
    const int E = m_.geo().n_embd;
    const size_t bytes = (size_t) rows * kStreams * E * 4;
    cudaStreamWaitEvent(in_, out_done_[c & 1], 0);   // the buffer's last rows are out
    cudaMemcpyAsync(sbuf_[c & 1], rows_h_ + (size_t) c * rows_ * kStreams * E, bytes, cudaMemcpyHostToDevice, in_);
    cudaEventRecord(in_done_[c & 1], in_);
    cudaStreamWaitEvent(st, in_done_[c & 1], 0);
}

void PromptPath::rows_out(int c, int rows, cudaStream_t st) {
    const int E = m_.geo().n_embd;
    const size_t bytes = (size_t) rows * kStreams * E * 4;
    cudaEventRecord(computed_[c & 1], st);
    cudaStreamWaitEvent(out_, computed_[c & 1], 0);
    cudaMemcpyAsync(rows_h_ + (size_t) c * rows_ * kStreams * E, sbuf_[c & 1], bytes, cudaMemcpyDeviceToHost, out_);
    cudaEventRecord(out_done_[c & 1], out_);
    // the next chunk in this buffer is embedded or copied in after this (rows_in waits; an embed is on `st` after it)
    cudaStreamWaitEvent(st, out_done_[c & 1], 0);
}

bool PromptPath::layer_begin(int l, int next, std::string& err) {
    if (stager_layer_ != l) stager_start(l);
    const uint64_t bb = kernels::cpu::expert_layout().blob_bytes(l);
    const int NE = m_.geo().n_expert;
    cudaStreamWaitEvent(copy_, layer_done_, 0);   // the last pass is through the slots
    for (int a = 0, gi = 0; a < NE; a += kGroup, ++gi) {
        const int n = std::min(kGroup, NE - a);
        for (int i = 0; i < n; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            const uint8_t* hb = stager_->wait(a + i);
            wait_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (const cudaError_t e = cudaMemcpyAsync((void*) slots_[(size_t) (a + i)], hb, bb, cudaMemcpyHostToDevice, copy_);
                e != cudaSuccess) {
                (void) cudaGetLastError();
                // Earlier groups' copies are still queued on copy_: drain them before the caller gives up on the
                // layer, so a slot is never reused while a copy writes into it. The device wait covers a stream
                // wait that itself failed. (Upstream retires the engine here; the fork reports the error.)
                if (cudaStreamSynchronize(copy_) != cudaSuccess) (void) cudaDeviceSynchronize();
                err = std::string("an expert's copy into the card failed: ") + cudaGetErrorString(e);
                return false;
            }
            stager_->issued_one(a + i, copy_);
        }
        cudaEventRecord(copied_[(size_t) gi], copy_);
        bytes_in_ += (uint64_t) n * bb;
    }
    // the serve watchdog: a group takes a minute or more, a layer of it seconds. The ring holds half a layer, so the copies
    // above went on only as the card finished the pass before: a read that hangs stops beating
    core::progress_beat();
    core::progress_tick();
    layer_ = l;
    stager_start(next);   // its reads run while this pass computes (each buffer's reuse waits for its DMA)
    return true;
}

void PromptPath::layer_end(cudaStream_t st) { cudaEventRecord(layer_done_, st); }

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    round_bf16_pack(x, xb_, (int64_t) rows * K, st);
    cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF,
                                          (int) K, xb_, CUDA_R_16BF, (int) K, &zero, y, CUDA_R_32F, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS BF16 product failed (" + std::to_string((int) s) + ")");
}

void PromptPath::experts(int which, int run, int64_t row0, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, P = rows * k;
    for (cudaEvent_t e : copied_) cudaStreamWaitEvent(st, e, 0);   // the layer's copies have landed
    // the run's pairs by expert (a chunk's -1 choices left out: they run with it), then their hidden rows a piece at a
    // time, each piece's experts' bounds cut to it
    bk::moe_sort(stash_[which].ids + (size_t) row0 * k, rows, k, NE, ex_sort_, ex_bounds_, ex_tok_, ex_dst_, ex_exp_, st);
    const size_t up_bytes = (size_t) F * (LT / 32) * 17;
    for (int q0 = 0; q0 < P; q0 += kPiece) {
        const int n = std::min(kPiece, P - q0);
        clip_bounds(ex_bounds_, NE, q0, n, pc_bounds_, st);
        mxp::plan_blocks(pc_bounds_, NE, pc_blk_, st);
        mxp::Product up;
        up.blobs = tab_;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = NE;
        up.act = latents(which, run);
        up.act_rows = run_rows();
        up.bounds = pc_bounds_;
        up.blk_off = pc_blk_;
        up.blocks = mxp::max_blocks(n, NE);
        up.ids = ex_tok_ + q0;
        up.dst = pc_h_;
        up.ld_dst = F;
        up.w_mxfp4 = true;
        mxp::run(up, st);
        relu2_routed_range(pc_h_, F, pc_bounds_, pc_bounds_ + NE, n, g.clamp, st);
        mxp::quantize_range(pc_h_, F, F, pc_hq_, kPiece, pc_bounds_, pc_bounds_ + NE, n, st);
        mxp::Product dn = up;
        dn.w_off = up_bytes;   // the blob's down half follows its up half
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.act = pc_hq_;
        dn.act_rows = kPiece;
        dn.ids = nullptr;
        dn.dst_ids = ex_dst_ + q0;
        dn.dst = pairs_;
        dn.ld_dst = LT;
        mxp::run(dn, st);
    }
}

}  // namespace basalt::models::mistral5
