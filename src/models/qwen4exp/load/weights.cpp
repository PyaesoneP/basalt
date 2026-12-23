#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::generate {

namespace {

// The readers take these vectors as F32. The pack holds the checkpoint's BF16; each is widened once on the device with
// the arithmetic its row needs (the RMSNorm gain 1 + w, the SSM decay -exp(A)). Matching is by the GGUF name (blk.N.<suffix>).
// PlusOne: 1 + w (the RMSNorm gain; the checkpoint stores the zero-centred weight). NegExp: -exp(a) (the SSM decay
// rate A = -exp(A_log)). Identity: the values as they are.
enum class Widen { Identity, PlusOne, NegExp };
struct WidenRule {
    const char* suffix;
    Widen mode;
};
const WidenRule kWidenRules[] = {
    {"hc_attn_norm.weight", Widen::PlusOne},
    {"hc_ffn_norm.weight", Widen::PlusOne},
    {"output_hc_norm.weight", Widen::PlusOne},
    {"attn_q_norm.weight", Widen::PlusOne},
    {"attn_k_norm.weight", Widen::PlusOne},
    {"indexer.q_norm.weight", Widen::PlusOne},
    {"indexer.k_norm.weight", Widen::PlusOne},
    {"ple_norm_conv.weight", Widen::PlusOne},
    {"ple_norm_key.weight", Widen::PlusOne},
    {"ple_norm_query.weight", Widen::PlusOne},
    {"ssm_a", Widen::NegExp},
    {"ssm_dt.bias", Widen::Identity},
    {"ssm_norm.weight", Widen::Identity},
    {"ssm_conv1d.weight", Widen::Identity},
    {"ple_conv1d.weight", Widen::Identity},
};

bool ends_with_name(const std::string& name, const char* suffix) {
    const std::string s = suffix;
    if (name == s) return true;
    return name.size() > s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0 &&
           name[name.size() - s.size() - 1] == '.';
}

// BF16 or F16 bits to F32 (exact), then the row's arithmetic in double, rounded once to F32 (the converter's own rule).
float widen_value(uint16_t bits, bool f16, Widen mode) {
    const float w = f16 ? basalt::kernels::f32_from_f16(bits) : __builtin_bit_cast(float, (uint32_t) bits << 16);
    switch (mode) {
        case Widen::PlusOne: return 1.0f + w;
        case Widen::NegExp: return (float) (-std::exp((double) w));
        default: return w;
    }
}

// The pack's BF16 vectors of the readers' table, read from the pack file on the host and uploaded as F32 before any
// reader captures a pointer to them. The index names each row's file and offset (`name file kind src_off src_bytes ...`).
bool widen_pack_vectors(const basalt::core::PackFiles& pack, basalt::core::WeightTable& wt, std::string& err) {
    std::ifstream idx(pack.index.path, std::ios::binary);
    if (!idx) { err = "widen: cannot open " + pack.index.path; return false; }
    idx.seekg((std::streamoff) pack.index.offset);
    std::string text((size_t) pack.index.bytes, '\0');
    if (!idx.read(text.data(), (std::streamsize) text.size())) { err = "widen: cannot read the index"; return false; }
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        std::istringstream f(line);
        std::string name;
        int file = 0, kind = 0;
        unsigned long long src_off = 0, src_bytes = 0;
        // 4: BF16 in the pack, 5: F16 (an EXL3 checkpoint's)
        if (!(f >> name >> file >> kind >> src_off >> src_bytes) || (kind != 4 && kind != 5)) continue;
        const bool f16 = kind == 5;
        // the PLE conv kernel reads an F16 conv1d as stored (load/vision.cpp)
        if (f16 && ends_with_name(name, "ple_conv1d.weight")) continue;
        const WidenRule* rule = nullptr;
        for (const WidenRule& r : kWidenRules)
            if (ends_with_name(name, r.suffix)) rule = &r;
        if (rule == nullptr) continue;
        const basalt::core::WeightRef* row = wt.find(name);
        const basalt::core::WeightKind want = f16 ? basalt::core::WeightKind::F16InF32 : basalt::core::WeightKind::Bf16InF32;
        if (row == nullptr || row->kind != want || row->elements * 2 != (int64_t) src_bytes) {
            err = "widen: " + name + " is not the 16-bit row it should be";
            return false;
        }
        if (file < 0 || file >= 4 || pack.files[file].path.empty()) { err = "widen: " + name + ": no pack file"; return false; }
        std::ifstream vals(pack.files[file].path, std::ios::binary);
        if (!vals) { err = "widen: cannot open " + pack.files[file].path; return false; }
        vals.seekg((std::streamoff) (pack.files[file].offset + src_off));
        std::vector<uint16_t> bf((size_t) src_bytes / 2);
        if (!vals.read(reinterpret_cast<char*>(bf.data()), (std::streamsize) src_bytes)) {
            err = "widen: cannot read " + name;
            return false;
        }
        std::vector<float> f32(bf.size());
        for (size_t i = 0; i < bf.size(); ++i) f32[i] = widen_value(bf[i], f16, rule->mode);
        void* dev = nullptr;
        if (cudaMalloc(&dev, f32.size() * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(dev, f32.data(), f32.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "widen: upload of " + name + " failed";
            return false;
        }
        if (!wt.rebind(name, dev)) { err = "widen: no row " + name; return false; }
    }
    return true;
}

}  // namespace

int weights(Context& context) {
    auto& o = *context.o;
    auto& srcs = *context.srcs;
    auto& pack_files = *context.pack_files;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& skip = *context.skip;
    auto& hc8_names = *context.hc8_names;
    auto& pool_bytes = *context.pool_bytes;

    // ---- the model's bytes from the model file's tables: the dense weights, the 8-bit copies, the draft layer, the head
    // and every expert (what the RAM and VRAM checks below weigh; the start's total is what its pass places).
    uint64_t model_bytes = 0, expert_total_bytes = 0, cuda0_fixed_bytes = 0;   // the latter: all but the cache fill
    for (int64_t l = 0; l < g.n_layers; ++l)
        expert_total_bytes += (uint64_t) g.n_expert * basalt::kernels::cpu::expert_layout().blob_bytes(l);
    // The default expert mode copies every expert into RAM and keeps it there, so a machine that cannot hold them would
    // swap until it froze.  When they do not fit, the experts are read from the file instead (the file tier, as
    // --mmap-experts), and with an expert profile the RAM takes the hottest that fit beside the GPU cache.  (A shared
    // arena may already be in RAM.)
    if (!o.mmap_experts && o.shared_expert_arena.empty()) {
        bool known = false;
        const uint64_t budget = basalt::platform::ram_budget(&known);
        if (known && expert_total_bytes > budget) {
            basalt::log::info("basalt generate", "the experts need %.1f GiB of RAM, %.1f GiB is available: reading them "
                                 "from the file, like --mmap-experts",
                         (double) expert_total_bytes / 1073741824.0,
                         (double) basalt::platform::available_memory() / 1073741824.0);
            o.mmap_experts = true;
            if (!o.expert_profile.empty()) o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        }
    }
    uint64_t dense_bytes = 0, mtp_bytes = 0, head_bytes = 0;
    std::set<std::string> index_names;
    for_each_index_name(pack_files.index, [&](const std::string& n) { index_names.insert(n); });
    const bool planned =
        basalt::core::NativeDense::plan_bytes(o.native_shards, true, 0, -1, dense_bytes, err) &&
        basalt::core::NativeHead::plan_bytes(o.native_shards, head_bytes, err) &&
        (o.mtp.empty() || o.spec < 2 ||
         basalt::core::MtpDrafter::plan_bytes(basalt::core::MtpFiles::from(srcs),
                                              basalt::core::MtpDrafter::draft_geometry(basalt::core::MtpFiles::from(srcs), g),
                                              mtp_bytes, err));
    if (planned) {
        // a layer split loads each stage's layers (the dense bytes partition) and the drafter's own copy of the head
        const bool draft_head = multi_gpu && !o.mtp.empty() && o.spec >= 2;
        cuda0_fixed_bytes = pool_bytes + dense_bytes + head_bytes + (draft_head ? head_bytes : 0) + mtp_bytes +
                            basalt::core::Verifier::hc8_plan_bytes(
                                [&](const std::string& n) { return index_names.count(n) > 0; }, g);
        model_bytes = cuda0_fixed_bytes + expert_total_bytes;
    } else {
        basalt::log::warn("basalt generate", "the model's size not computed: %s", err.c_str());
    }
    void* arena = nullptr;
    if (const cudaError_t ce = cudaMalloc(&arena, pool_bytes); ce != cudaSuccess) {
        // the arena is the first large allocation and its size does not depend on the context, so what is
        // missing is held by something else: say how much was free
        cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        basalt::log::error("basalt generate", "cudaMalloc(%llu) for the weight arena failed (%s): %llu MiB of %llu "
                             "MiB VRAM free on this GPU. The arena is allocated first, before the KV and expert "
                             "caches: another program (or an engine that is still exiting) holds the rest - "
                             "nvidia-smi / rocm-smi lists them",
                     (unsigned long long) pool_bytes, cudaGetErrorString(ce), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        return 1;
    }
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    basalt::core::WeightTable wt;
    if (!wt.load(pack_files, arena, pool_bytes, err, skip.empty() ? nullptr : &skip, true, context.reads)) {
        return fatal_start_error(err);
    }
    // every tensor's shape and engine form against what the kernels read (skipped rows keep their metadata)
    if (!basalt::core::check_all(wt, g, err)) {
        return fatal_start_error(o.model + ": " + err);
    }
    // a pack that keeps the checkpoint's 16-bit vectors, as its hc_attn_norm shows (BF16, or an EXL3 checkpoint's F16,
    // whose other vectors mix BF16 and F16): those the readers take as F32 are widened once on the device (exact)
    if (const basalt::core::WeightRef* hn = wt.find("blk.0.hc_attn_norm.weight");
        hn != nullptr && basalt::core::is_w16(*hn) && !widen_pack_vectors(pack_files, wt, err)) {
        return fatal_start_error(err);
    }
    basalt::log::info("basalt generate", "%llu MiB of weights from %s laid out in %.1f s (%zu tensors "
                         "skipped: served from the source tensors)",
                 (unsigned long long) (pool_bytes >> 20), o.model.c_str(), load_s(), skip.size());
    if (!hc8_names.empty()) {
        // the matrices held only as 8-bit copies are registered from the model file's table
        for (const std::string& n : hc8_names) {
            const basalt::core::WeightRef* r0 = wt.find(n);
            const void* q = r0 ? basalt::core::hc8_table_adopt(n, nullptr, (int) r0->ne1, (int) r0->ne0, *context.reads) : nullptr;
            if (q == nullptr || !wt.rebind(n, q)) {
                basalt::log::error("basalt generate", "hc8: no 8-bit copy of %s", n.c_str());
                return 1;
            }
        }
        for (const auto& kv : wt.all())   // the injections stay bf16 in the arena, with copies beside them
            if (kv.first.ends_with("_inject.weight") && kv.first.find(".hc_") != std::string::npos && kv.second.data &&
                basalt::core::hc8_table_adopt(kv.first, (const uint16_t*) kv.second.data, (int) kv.second.ne1,
                                              (int) kv.second.ne0, *context.reads) == nullptr) {
                basalt::log::error("basalt generate", "hc8: no 8-bit copy of %s", kv.first.c_str());
                return 1;
            }
        basalt::log::info("basalt hc8", "%zu hyper-connection matrices held only as 8-bit copies (%.0f MiB of copies) "
                             "in %.1f s",
                     hc8_names.size(), (double) basalt::kernels::hc8_bytes() / 1048576.0, load_s());
    }

    basalt::core::NativeDense native_dense;
    {
        if (!native_dense.load(o.native_shards, wt, err, true, 0, -1, nullptr, 0, context.reads)) {
            basalt::log::error("basalt generate", "native dense projections: %s", err.c_str());
            return 1;
        }
        basalt::log::info("basalt generate", "%zu native projection matrices, %.2f MiB of weights, in %.1f s",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }

    // The fused hyper-connection read needs the layout where R lags by one pending write; the per-stage measurement
    // needs the unfused layout of R.
    basalt::core::layer_set_fused_gr(!o.gpu_stages && !o.stage_timing);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (basalt/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        if (cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            basalt::log::error("basalt generate", "cannot allocate the image position table");
            return 1;
        }
        basalt::kernels::mrope_table_set(d_mrope);
    }
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    std::string cvec_summary = "0";
    if (!o.cvec_files.empty()) {
        std::string ce;
        if (!cli::load_control_vectors(o, g, cvec_summary, ce)) {
            basalt::log::error("basalt generate", "control vector: %s", ce.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        basalt::log::error("basalt generate", "--max-context %lld cannot hold %zu prompt + %lld new tokens",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    basalt::core::SessionState ss;
    void* sbuf = nullptr;   // allocated after the layer-split search, sized to CUDA0's own layer range (the carve)
    // The engine runs its captured graphs and kernels on its own stream, not the legacy default stream: every
    // session call - `session_capture`, `session_replay`, `session_token` and `session_loop` - is handed that stream,
    // because a launch through stream 0 carries a large fixed per-launch cost.
    cudaStream_t main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess) {
        basalt::log::error("basalt generate", "cannot create the main stream");
        return 1;
    }
    void* const main_cs = (void*) main_stream;

    basalt::core::Doorbell db;
    if (basalt::core::doorbell_init(g, K, db) == 0) {
        basalt::log::error("basalt generate", "doorbell_init failed");
        return 1;
    }
    ss.db = &db;


    context.model_bytes = &model_bytes;
    context.expert_total_bytes = &expert_total_bytes;
    context.cuda0_fixed_bytes = &cuda0_fixed_bytes;
    context.arena = &arena;
    context.wt = &wt;
    context.d_mrope = &d_mrope;
    context.mrope_host = &mrope_host;
    context.cvec_summary = &cvec_summary;
    context.ss = &ss;
    context.sbuf = &sbuf;
    context.main_stream = &main_stream;
    context.main_cs = &main_cs;
    context.db = &db;
    return vision(context);
}

}
