// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to Experts.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    experts_.reset();   // its thread first, then what it reads
    if (expert_rows_) cudaFreeHost(expert_rows_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 128 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::head_ready(std::string& err) {
    if (!head_lent_) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const TensorRef* t = pack_.find("output");
    core::LoadPlan reads;
    core::LoadItem it;
    it.file = reads.file_fd(fd_);
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = const_cast<uint16_t*>(head_.w);
    it.device = device_;
    it.count = 0;   // not a start's
    reads.add(it);
    core::Loader loader;
    if (!loader.run(reads, err)) {
        err = "reading the head back: " + err;
        return false;
    }
    head_lent_ = false;
    basalt::log::info("basalt mistral5", "the head read back from the pack (%.0f MiB in %.2f s)",
                      (double) t->bytes / (double) kMiB,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

bool Mistral5Model::load(const program::CommonOptions& o, std::string& err, bool& refused) {
    refused = false;
    o_ = &o;
    const std::string& path = o.model;
    if (!open_pack(path, pack_, err)) return false;
    cudaGetDevice(&device_);
    if (!o.kv.empty() && o.kv != "fp8" && o.kv != "int8") {
        err = "--kv " + o.kv + ": mistral5 keeps its sparse attention's rows as fp8 (the default) or int8";
        refused = true;
        return false;
    }
    kv_ = o.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    if (o.kv_resident < 0) {
        err = "--kv-resident must be >= 0";
        refused = true;
        return false;
    }
    if (o.gpus.cards.size() > 1) {
        err = "mistral5 runs on one card";
        refused = true;
        return false;
    }
    if (o.vision && (!pack_.geo.vision || !o.vision_in_engine)) {   // the tower runs in this process (--vision) or not at all
        err = !pack_.geo.vision ? "mistral5: this pack holds no vision tower (start without --vision)"
                                : "mistral5: --vision-external's encoder is another model's: use --vision";
        refused = true;
        return false;
    }
    const Geometry& g = pack_.geo;
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) {
        err = "cannot open " + path;
        return false;
    }
    core::LoadPlan reads;
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) {
            err = "token_embd is not BF16 [n_vocab][n_embd]";
            return false;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        void* host = nullptr;
        if (cudaHostAlloc(&host, t->bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
            void* dev = nullptr;
            if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
                cudaFreeHost(host);
                err = "cannot map the token embedding";
                return false;
            }
            embd_host_ = static_cast<uint16_t*>(host);
            embd_dev_ = static_cast<uint16_t*>(dev);
            it.host = static_cast<uint8_t*>(host);
        } else {
            cudaGetLastError();
            void* dev = device_buf(t->bytes);
            if (!dev) {
                err = "cannot pin the token embedding, nor place it in VRAM";
                return false;
            }
            embd_dev_ = static_cast<uint16_t*>(dev);
            it.dev = dev;
            it.device = device_;
        }
        reads.add(it);
    }
    if (!bf16("output", V, E, reads, file, head_, err) || !(output_norm_ = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_ = small("readout", kStreams, reads, file, err)))
        return false;

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) || !mx8(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return false;
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return false;
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!bf16(b + "gdp_in", in_rows, E, reads, file, d.in, err) || !bf16(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                return false;
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return false;
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                return false;
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && o.spec >= 2) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return false;
        mtp_ = true;
        drafts_ = std::min({o.spec - 1, g.mtp_depth, kMaxDrafts});
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17) {
            err = "experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry";
            return false;
        }

    // the context: what the weights leave, less the card's reserve
    const int64_t want = o.max_context;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        err = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        refused = true;
        return false;
    }
    {
        core::Loader loader;
        if (!loader.prepare({device_}, err) || !core::place_start(loader, reads, err)) return false;
    }
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const int reserve_mib = o.vram_reserve_given ? o.vram_reserve_mib : kReserveMib;
    kv_card_ = o.kv_resident > 0 ? std::min<int64_t>(o.kv_resident, want) : want;
    const uint64_t need = session_bytes(g, want, kv_card_, kv_, mtp_);
    if (need + (uint64_t) reserve_mib * kMiB > free_b) {
        err = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB beside the weights, " +
              std::to_string(free_b >> 20) + " MiB free with a " + std::to_string(reserve_mib) +
              " MiB reserve; lower --max-context or keep fewer positions' rows on the card (--kv-resident)";
        refused = true;
        return false;
    }
    ctx_ = want;

    // the routed experts: the layout read as gateless MXFP4 against MXFP8 activations, then their places
    std::vector<uint8_t> text;
    if (!pack_.file.read("experts.layout", text, err)) return false;
    if (!kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), (int64_t) pack_.experts.size(), g.n_expert,
                                               err, g.n_latent, g.n_ff_exp, 0.f, g.clamp))
        return false;
    if (cudaHostAlloc((void**) &expert_rows_, (size_t) kMoePairs * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        expert_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    if (!(experts_ = Experts::make(*this, expert_rows_, err))) return false;
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card (DeltaProduct and head BF16), experts (MXFP4) %.2f GiB "
                      "from the pack, embedding %.2f GiB in %s; context %lld, %s KV%s%s",
                      (double) weight_bytes_ / (double) kGiB, (double) kernels::cpu::expert_layout().total / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Fp8 ? "fp8" : "int8",
                      kv_card_ < ctx_ ? (" (" + std::to_string(kv_card_) + " positions on the card, the rest in RAM)").c_str() : "",
                      mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return true;
}

}  // namespace basalt::models::mistral5
