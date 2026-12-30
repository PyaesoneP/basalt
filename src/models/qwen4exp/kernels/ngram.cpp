// src/models/qwen4exp/kernels/ngram.cpp - the PLE n-gram hash and the IQ4_NL table read.
//
// See include/basalt/models/qwen4exp/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/kernels/fp8block.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <vector>
#include <stdexcept>
#include "basalt/log.hpp"


namespace basalt::kernels {

PleConsts ple_artifact_consts() {
    // the GGUF metadata, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == PLE_EOS_TOKEN_ID;
            ctx[s] = cut ? PLE_EOS_TOKEN_ID : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out160) {
    for (int b = 0; b < ple_head_dim() / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

// ---------------------------------------------------------------------------------------------------
enum class PleFormat { IQ4_NL, Q5_0, Q5_1, Q8_0, BF16, EXL3, FP8 };

static_assert(PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES_EXL3_MAX, "row buffers too small");

namespace {
// the mul1 codebook, one fp16 FMA rounded once (exllamav3 decode_3inst<2>; tools/exl3_ref.py mul1_table): all 65536 states
const float* exl3_mul1_table() {
    static const std::vector<float> t = [] {
        std::vector<float> v(65536);
        const double kinv = f32_from_f16(0x1eee), kbias = f32_from_f16(0xc931);
        for (uint32_t st = 0; st < 65536; ++st) {
            const uint32_t x = st * 0x83DCD12Du;
            const double h = 1024.0 + (double) ((x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24));
            const double exact = h * kinv + kbias;   // exact in double; rounded once to fp16 below
            uint16_t c = f16_from_f32((float) exact);
            // (the float step can round to an fp16 tie; pick the nearest of c and its neighbours, ties to even)
            double best = std::fabs(exact - f32_from_f16(c));
            for (int d : {-1, 1}) {
                const uint16_t n = (uint16_t) (c + d);
                const double e = std::fabs(exact - f32_from_f16(n));
                if (e < best || (e == best && (n & 1) == 0)) { best = e; c = n; }
            }
            v[st] = f32_from_f16(c);
        }
        return v;
    }();
    return t.data();
}
// one ring of 160 K-bit steps (exllamav3 modules/quant/exl3_lib/ngram_codec.py unpack_rows): word 0 the fp16 scale, then
// the stream - bits [i K, (i + 1) K) are the low K bits of step i's state, its higher bits the preceding steps' (mod 160)
void exl3_ngram_row(const uint8_t* row, int K, const float* bias, float* out160) {
    const int hd = ple_head_dim();
    uint16_t w[1 + PLE_HEAD_DIM_MAX / 2];
    const int words = hd * K / 16;
    std::memcpy(w, row, (size_t) (1 + words) * 2);
    const float scale = f32_from_f16(w[0]);
    const uint16_t* st = w + 1;
    uint32_t sym[PLE_HEAD_DIM_MAX];
    const uint32_t mask = (1u << K) - 1u;
    for (int i = 0; i < hd; ++i) {
        const int bit = i * K, wi = bit >> 4;
        const uint32_t win = (uint32_t) st[wi] | ((uint32_t) st[(wi + 1) % words] << 16);
        sym[i] = (win >> (bit & 15)) & mask;
    }
    const float* cb = exl3_mul1_table();
    const int span = (15 + K) / K;
    for (int i = 0; i < hd; ++i) {
        uint32_t state = 0;
        for (int j = 0; j < span; ++j) state |= sym[(i - j + hd) % hd] << (j * K);
        out160[i] = cb[state & 0xFFFFu] * scale + bias[i];
    }
}
}  // namespace

struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    PleFormat fmt = PleFormat::IQ4_NL;
    mutable std::atomic<uint64_t> bytes_read{0};
    // Direct mode: the mapping above is released after the header parse and every row comes
    // from an SSD read into `raw` (see PleReader).
    PleIo mode = PleIo::Mmap;
    basalt::ngram::PleReader reader;
    // `ring_mu` guards the single-token slot (ticket, pending, rows) and the prefetch ring (n_prefetch,
    // prefetch_tickets, prefetch_keys). It is held only to read or change those fields, never across a reader
    // wait or an SSD read. The ring and the slot belong to the decode path; the prompt path uses `gather_rows`.
    std::mutex ring_mu;
    basalt::ngram::PleReader::Ticket ticket;
    bool pending = false;
    bool locked = false;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    // The ring holds `n_prefetch` tokens in order: token t's rows at prefetch_keys[t * 16], their bytes at
    // prefetch_raw + t * 16 * rb. Each reader request (`n_tickets` of them) covers a run of consecutive tokens.
    static constexpr size_t kMaxPrefetch = 64;
    size_t n_prefetch = 0;
    size_t n_tickets = 0;
    basalt::ngram::PleReader::Ticket prefetch_tickets[kMaxPrefetch] = {};
    uint32_t prefetch_keys[kMaxPrefetch * PLE_N_HEADS] = {};
    uint8_t prefetch_raw[kMaxPrefetch * PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    /// Appends `n` tokens' rows to the ring as one reader request (`ring_mu` held, room checked by the caller).
    void ring_issue(const uint32_t* rows, size_t n) {
        uint32_t* keys = prefetch_keys + n_prefetch * PLE_N_HEADS;
        std::memcpy(keys, rows, n * PLE_N_HEADS * sizeof(uint32_t));
        prefetch_tickets[n_tickets++] = reader.issue(keys, n * PLE_N_HEADS, prefetch_raw + n_prefetch * PLE_N_HEADS * rb);
        n_prefetch += n;
    }
    uint32_t rb = ple_row_bytes();      // bytes per row
    // EXL3 (open_exl3): bits per step, each head's bias and first row
    int exl3_k = 0;
    float exl3_bias[PLE_N_HEADS][PLE_HEAD_DIM_MAX] = {};
    uint64_t exl3_head0[PLE_N_HEADS] = {};
    // FP8 (open_fp8): each run of shards is a read-only mapping of its file, rows [row0, row0 + rows) from `base`
    struct Fp8Seg {
        basalt::platform::MappedFile map;
        const uint8_t* base = nullptr;
        uint64_t row0 = 0, rows = 0;
    };
    std::vector<Fp8Seg> fp8;
    // With an unbuffered open (the default): one reader per segment file, so rows arrive as 4 KiB page reads
    // instead of page faults on a mapping of the whole table.  `fp8` then holds the segments' row ranges only
    // (no mapping), and `fp8_direct` says the rows come from `fp8_readers`.
    std::vector<std::unique_ptr<basalt::ngram::PleReader>> fp8_readers;
    bool fp8_direct = false;
    float fp8_scale = 1.0f;
    PleConsts consts = ple_artifact_consts();
    /// The mapped bytes of row `r` (FP8), or null when no segment holds it.
    const uint8_t* fp8_row(uint64_t r) const {
        for (const Fp8Seg& s : fp8)
            if (r >= s.row0 && r - s.row0 < s.rows) return s.base + (size_t) (r - s.row0) * rb;
        return nullptr;
    }
    void decode(const uint8_t* raw, float* out160, uint32_t row) const {
        if (fmt == PleFormat::FP8) {
            for (int j = 0; j < ple_head_dim(); ++j) out160[j] = basalt::kernels::fp8b::e4m3_value(raw[j]) * fp8_scale;
            return;
        }
        if (fmt == PleFormat::EXL3) {
            int h = PLE_N_HEADS - 1;
            while (h > 0 && row < exl3_head0[h]) --h;
            exl3_ngram_row(raw, exl3_k, exl3_bias[h], out160);
            return;
        }
        switch (fmt) {
        case PleFormat::Q5_0:
            for (int b = 0; b < ple_head_dim() / 32; ++b) basalt::dequantize_q5_0(raw + (size_t) b * 22, out160 + b * 32);
            break;
        case PleFormat::Q5_1:
            for (int b = 0; b < ple_head_dim() / 32; ++b) basalt::dequantize_q5_1(raw + (size_t) b * 24, out160 + b * 32);
            break;
        case PleFormat::Q8_0:
            for (int b = 0; b < ple_head_dim() / 32; ++b) basalt::dequantize_q8_0(raw + (size_t) b * 34, out160 + b * 32);
            break;
        case PleFormat::BF16:
            for (int j = 0; j < ple_head_dim(); ++j) {
                uint16_t u;
                std::memcpy(&u, raw + 2 * (size_t) j, 2);
                const uint32_t w = (uint32_t) u << 16;
                float f;
                std::memcpy(&f, &w, 4);
                out160[j] = f;
            }
            break;
        default: iq4nl_dequant_row(raw, out160); break;
        }
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

namespace {
/// How the file's own metadata says its table is hashed: each model of the family has its own head sizes. Returns why it
/// cannot be used, or nothing.
std::string read_consts(const GgufFile& file, uint64_t rows, PleConsts& c) {
    const MetaValue* const arch = file.get("general.architecture");
    if (arch == nullptr) return {};   // (a shard with the table alone, as the original's second, says nothing of the model)
    const auto numbers = [&](const char* name, uint64_t* to, size_t n) {
        const MetaValue* const v = arch == nullptr ? nullptr : file.get(arch->s + ".ple." + name);
        if (v == nullptr || v->items.size() != n) return false;
        for (size_t i = 0; i < n; ++i) to[i] = v->items[i].u;
        return true;
    };
    if (!numbers("layer_multipliers", c.mult, NGRAM_SIZE) || !numbers("head_vocab_sizes", c.vocab, PLE_N_HEADS) || !numbers("head_offsets", c.offset, PLE_N_HEADS))
        return "the metadata does not say how the n-gram table is hashed (ple.layer_multipliers, ple.head_vocab_sizes, ple.head_offsets)";
    for (int h = 0; h < PLE_N_HEADS; ++h)
        if (c.vocab[h] == 0 || c.offset[h] + c.vocab[h] > rows) return "the n-gram table is shorter than its metadata says";
    return {};
}
}  // namespace

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.
    if (t->shape.size() != 2 || t->shape[0] != (uint64_t) ple_head_dim()) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    // IQ4_NL, Q5_0, Q5_1, Q8_0 or BF16 rows
    if (std::strcmp(t->type_name(), "IQ4_NL") == 0) impl_->fmt = PleFormat::IQ4_NL;
    else if (std::strcmp(t->type_name(), "Q5_0") == 0) impl_->fmt = PleFormat::Q5_0;
    else if (std::strcmp(t->type_name(), "Q5_1") == 0) impl_->fmt = PleFormat::Q5_1;
    else if (std::strcmp(t->type_name(), "Q8_0") == 0) impl_->fmt = PleFormat::Q8_0;
    else if (std::strcmp(t->type_name(), "BF16") == 0) impl_->fmt = PleFormat::BF16;
    else {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not IQ4_NL, Q5_0, Q5_1, Q8_0 or BF16";
        close();
        return false;
    }
    impl_->rb = impl_->fmt == PleFormat::Q8_0 ? ple_row_bytes_q8_0()
              : impl_->fmt == PleFormat::Q5_0 ? ple_row_bytes_q5_0()
              : impl_->fmt == PleFormat::Q5_1 ? ple_row_bytes_q5_1()
              : impl_->fmt == PleFormat::BF16 ? ple_row_bytes_bf16() : ple_row_bytes();
    if (err = read_consts(*impl_->file, t->shape[1], impl_->consts); !err.empty()) {
        close();
        return false;
    }
    // PleReader's row_bytes is a runtime parameter: every format's rows go through the same generic path
    // (ple_reader_test --selftest covers straddling, caching, in-flight tickets, keep-alive).
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (alone ? need != have : t->offset + need > have) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err,
                                impl_->rb)) {
            close();
            return false;
        }
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    }
    if (io.mode == PleIo::Mmap && io.lock && impl_->data != nullptr) {
        const uint64_t page = 4096;
        const uintptr_t a0 = (uintptr_t) impl_->data & ~(uintptr_t) (page - 1);
        const uintptr_t a1 = (uintptr_t) impl_->data + (uintptr_t) need;
        // The pages are asked for ahead and locked; where the OS refuses, touching them gets them resident, which is
        // what the decode path needs.
        // The bytes placed go out as the engine's load lines, under their own target (outside the model total).
        basalt::core::LoadProgress prog("ngram", a1 - a0);
        uint64_t reported = 0;
        const basalt::platform::LockResult lr = basalt::platform::lock_view(
            (void*) a0, a1 - a0, [&](uint64_t done) { prog.add(done - reported); reported = done; });
        impl_->locked = lr.ok && lr.locked_bytes >= a1 - a0;
        if (!impl_->locked) {
            basalt::log::warn("basalt", "PLE table lock incomplete (%s): touching its pages instead",
                         lr.note.c_str());
            volatile uint8_t sink = 0;
            for (uintptr_t p = a0 + (uintptr_t) reported; p < a1; p += page) {
                sink = sink + *(const volatile uint8_t*) p;
                if (((p - a0) & ((256u << 20) - 1)) == 0) { prog.add((p - a0) - reported); reported = p - a0; }
            }
            (void) sink;
        }
        prog.finish();
    }
    impl_->mode = io.mode;
    return true;
}

// turboderp's n-gram table, the `ngram` section of an EXL3 pack (tools/convert/checkpoint_exl3.py wrote the index: the
// section, its size, the rows' and bias's offsets in it, and the head offsets).  Direct reads only: the rows come
// through PleReader as any table's.
bool PleTable::open_exl3(const std::string& index_text, const std::string& path, uint64_t section_offset,
                         uint64_t section_bytes, const std::string& source, std::string& err, const PleIoOptions& io) {
    close();
    std::istringstream in(index_text);
    std::string line, section;
    uint64_t size = 0, rows = 0, table_off = 0, bias_off = 0, head[PLE_N_HEADS] = {};
    int K = 0, rb = 0;
    if (!std::getline(in, line) || line != "basalt exl3 ngram v2") {
        err = source + ": not an EXL3 n-gram index this engine reads (its first line must be 'basalt exl3 ngram v2')";
        return false;
    }
    while (std::getline(in, line)) {
        std::istringstream is(line);
        std::string key;
        if (!(is >> key)) continue;
        if (key == "section") is >> section;
        else if (key == "size") is >> size;
        else if (key == "K") is >> K;
        else if (key == "rows") is >> rows;
        else if (key == "row_bytes") is >> rb;
        else if (key == "table_offset") is >> table_off;
        else if (key == "bias_offset") is >> bias_off;
        else if (key == "head_offsets") for (auto& h : head) is >> h;
    }
    const PleConsts c = ple_artifact_consts();
    bool heads_ok = true;
    for (int h = 0; h < PLE_N_HEADS; ++h) heads_ok = heads_ok && head[h] == c.offset[h];
    if (section != "ngram" || K < 1 || K > 8 || rb != 2 + ple_head_dim() * K / 8 || rows != PLE_TABLE_ROWS || !heads_ok) {
        err = source + ": not an EXL3 n-gram index this engine reads (section ngram, K 1..8, the model's 320001536 "
                        "rows and head offsets)";
        return false;
    }
    const uint64_t bias_bytes = (uint64_t) PLE_N_HEADS * ple_head_dim() * 2;
    if (path.empty() || size != section_bytes || table_off > size || rows > (size - table_off) / (uint64_t) rb ||
        bias_off > size || bias_bytes > size - bias_off) {
        err = source + ": the pack's ngram section is missing or not the " + std::to_string(size) +
              "-byte table the index describes";
        return false;
    }
    if (io.mode != PleIo::Direct) {
        err = "the EXL3 n-gram table is read with --ple-io direct only";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    std::vector<uint16_t> bias((size_t) PLE_N_HEADS * ple_head_dim());
    f.seekg((std::streamoff) (section_offset + bias_off));
    if (!f || !f.read((char*) bias.data(), (std::streamsize) bias_bytes)) {
        err = source + ": cannot read the head bias from " + path;
        return false;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        impl_->exl3_head0[h] = head[h];
        for (int j = 0; j < ple_head_dim(); ++j)
            impl_->exl3_bias[h][j] = f32_from_f16(bias[(size_t) h * ple_head_dim() + j]);
    }
    impl_->fmt = PleFormat::EXL3;
    impl_->exl3_k = K;
    impl_->rb = (uint32_t) rb;
    impl_->n_rows = rows;
    if (!impl_->reader.open(path, section_offset + table_off, rows, io.max_inflight, io.cache_rows, err, impl_->rb)) {
        close();
        return false;
    }
    impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
    impl_->mode = PleIo::Direct;
    basalt::log::info("basalt", "n-gram table: EXL3 (K %d, %d-byte rows) read from the pack's ngram section", K, rb);
    return true;
}

// The FP8 n-gram table (tools/convert/checkpoint_qwen4exp.py writes the index). The rows are E4M3 codes times the
// table's BF16 scale, read from each run of shards where the checkpoint's file holds them.
bool PleTable::open_fp8(const std::string& index_text, const std::string& source, std::string& err, const PleIoOptions& io) {
    close();
    std::istringstream in(index_text);
    std::string line;
    if (!std::getline(in, line) || line != "basalt fp8 ngram v1") {
        err = source + ": not an FP8 n-gram index (its first line must be 'basalt fp8 ngram v1')";
        return false;
    }
    struct Seg {
        uint64_t rows = 0, off = 0, size = 0;
        std::string path;
    };
    uint64_t rows = 0, scale_bits = 0, nseg = 0;
    int rb = 0, dim = 0;
    int64_t mult[3] = {}, offs[PLE_N_HEADS] = {}, vocab[PLE_N_HEADS] = {};
    std::vector<Seg> segs;
    while (std::getline(in, line)) {
        std::istringstream is(line);
        std::string key;
        if (!(is >> key)) continue;
        if (key == "rows") is >> rows;
        else if (key == "row_bytes") is >> rb;
        else if (key == "dim") is >> dim;
        else if (key == "scale_bits") is >> scale_bits;
        else if (key == "mult") for (auto& v : mult) is >> v;
        else if (key == "head_offsets") for (auto& v : offs) is >> v;
        else if (key == "head_vocab_sizes") for (auto& v : vocab) is >> v;
        else if (key == "segments") is >> nseg;
        else if (key == "seg") {
            Seg s;
            is >> s.rows >> s.off >> s.size;
            std::getline(is >> std::ws, s.path);
            segs.push_back(s);
        }
    }
    if (rb != ple_row_bytes_fp8() || dim != ple_head_dim() || scale_bits > 0xFFFF || nseg != segs.size() || segs.empty()) {
        err = source + ": not an FP8 n-gram index this engine reads (rows of " + std::to_string(ple_row_bytes_fp8()) +
              " bytes, " + std::to_string(ple_head_dim()) + " values, one segment list)";
        return false;
    }
    uint64_t total = 0;
    for (const Seg& s : segs) total += s.rows;
    if (total != rows) {
        err = source + ": the segments hold " + std::to_string(total) + " rows, the index says " + std::to_string(rows);
        return false;
    }
    int64_t run = 0;
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        if (offs[h] != run || vocab[h] <= 0) {
            err = source + ": head " + std::to_string(h) + " does not continue the running sum of the vocabulary sizes";
            return false;
        }
        run += vocab[h];
    }
    if ((uint64_t) run > rows) {
        err = source + ": the heads address " + std::to_string(run) + " rows, the table has " + std::to_string(rows);
        return false;
    }
    uint32_t bits = (uint32_t) scale_bits << 16;
    float scale = 0.f;
    std::memcpy(&scale, &bits, sizeof scale);
    impl_->fp8_scale = scale;
    impl_->consts = PleConsts{};
    for (int j = 0; j < 3; ++j) impl_->consts.mult[j] = (uint64_t) mult[j];
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        impl_->consts.vocab[h] = (uint64_t) vocab[h];
        impl_->consts.offset[h] = (uint64_t) offs[h];
    }
    impl_->fmt = PleFormat::FP8;
    impl_->rb = (uint32_t) rb;
    impl_->n_rows = rows;
    impl_->data = nullptr;
    impl_->mode = PleIo::Mmap;   // the rows come from the readers below or from the mappings; never the GGUF reader

    if (io.mode == PleIo::Direct) {
        // The rows arrive as 4 KiB page reads through one reader per segment file - the reader every other
        // table format uses - instead of page faults on a mapping of the whole table, which a machine under
        // memory pressure turns into milliseconds per token.  The configured in-flight depth and row cache
        // are split across the segments, so the totals stay as asked.
        const uint32_t per_inflight = std::max<uint32_t>(1, io.max_inflight / (uint32_t) segs.size());
        const uint64_t per_cache = io.cache_rows / segs.size();
        // One reader per segment, each with its own file: the readers' in-flight depths are what the drive sees
        // at once, so each file's issuing pool is sized to its reader's depth rather than the platform default
        // (which suits a single reader owning the drive) - eleven defaults' pools would be thousands of threads.
        const uint32_t per_workers = std::min<uint32_t>(256, per_inflight + 8);
        std::vector<std::unique_ptr<basalt::ngram::PleReader>> readers;
        std::vector<Impl::Fp8Seg> ranges;
        readers.reserve(segs.size());
        uint64_t row0 = 0;
        bool ok = true;
        for (const Seg& s : segs) {
            auto rd = std::make_unique<basalt::ngram::PleReader>();
            if (!rd->open(s.path, s.off, s.rows, per_inflight, per_cache, err, (uint32_t) rb, per_workers)) {
                err = source + ": " + s.path + ": " + err;
                ok = false;
                break;
            }
            rd->set_keepalive(io.keepalive_ms, io.keepalive_window_s);
            Impl::Fp8Seg seg;
            seg.row0 = row0;
            seg.rows = s.rows;
            ranges.push_back(std::move(seg));
            readers.push_back(std::move(rd));
            row0 += s.rows;
        }
        if (ok) {
            impl_->fp8 = std::move(ranges);
            impl_->fp8_readers = std::move(readers);
            impl_->fp8_direct = true;
            basalt::log::info("basalt", "n-gram table: FP8 (%llu rows of %d bytes, scale %g) read from %zu files "
                             "through unbuffered readers (%u page reads in flight each)",
                             (unsigned long long) rows, rb, (double) scale, segs.size(), per_inflight);
            return true;
        }
        // The readers close with `readers`.  The table falls back to the mappings below: a filesystem
        // without unbuffered reads still serves the same rows, only slower under memory pressure.
        basalt::log::warn("basalt", "FP8 n-gram table: unbuffered readers unavailable (%s); rows are read from "
                         "mappings instead", err.c_str());
        err.clear();
    }

    std::vector<Impl::Fp8Seg> maps;
    maps.reserve(segs.size());
    uint64_t row0 = 0;
    for (const Seg& s : segs) {
        std::string merr;
        std::optional<basalt::platform::MappedFile> m = basalt::platform::MappedFile::open_ro(s.path, &merr);
        if (!m) {
            err = source + ": " + s.path + ": " + merr;
            return false;
        }
        if (m->file_size() != s.size || s.off + s.rows * (uint64_t) rb > s.size) {
            err = source + ": " + s.path + " is not the file the index was made from";
            return false;
        }
        Impl::Fp8Seg seg;
        seg.base = m->data() + s.off;
        seg.row0 = row0;
        seg.rows = s.rows;
        seg.map = std::move(*m);
        maps.push_back(std::move(seg));
        row0 += s.rows;
    }
    impl_->fp8 = std::move(maps);
    basalt::log::info("basalt", "n-gram table: FP8 (%llu rows of %d bytes, scale %g) read in place from %zu files",
                 (unsigned long long) rows, rb, (double) scale, segs.size());
    return true;
}

PleConsts PleTable::consts() const { return impl_->consts; }

void PleTable::wait_prefetches() {
    basalt::ngram::PleReader::Ticket claimed[Impl::kMaxPrefetch];
    size_t n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        n = impl_->n_tickets;
        std::memcpy(claimed, impl_->prefetch_tickets, n * sizeof(claimed[0]));
        impl_->n_prefetch = 0;
        impl_->n_tickets = 0;
    }
    std::string dummy;
    for (size_t i = 0; i < n; ++i) (void) impl_->reader.collect(claimed[i], dummy);
}

void PleTable::prefetch_rows(const uint32_t* rows16) {
    if (impl_->mode != PleIo::Direct) {
        if (!impl_->locked && impl_->data)
            basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
        return;
    }
    if (!impl_->reader.is_open()) return;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(impl_->ring_mu);
            for (size_t i = 0; i < impl_->n_prefetch; ++i)
                if (std::memcmp(impl_->prefetch_keys + i * PLE_N_HEADS, rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
            if (impl_->n_prefetch < Impl::kMaxPrefetch) {
                impl_->ring_issue(rows16, 1);
                return;
            }
        }
        wait_prefetches();    // the ring is full: drain it outside the lock, then take a slot
    }
}

void PleTable::prefetch_batch(const uint32_t* rows, size_t n_tokens) {
    if (impl_->mode != PleIo::Direct) {
        if (!impl_->locked && impl_->data)
            basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows, n_tokens * PLE_N_HEADS);
        return;
    }
    if (!impl_->reader.is_open() || n_tokens == 0 || n_tokens > Impl::kMaxPrefetch) return;
    std::lock_guard<std::mutex> lk(impl_->ring_mu);
    const size_t have = std::min(impl_->n_prefetch, n_tokens);
    // The ring holds other tokens: leave it. Draining it here would wait for its reads on the caller's thread;
    // `gather_batch` drains it and reads the window itself.
    if (std::memcmp(impl_->prefetch_keys, rows, have * PLE_N_HEADS * sizeof(uint32_t)) != 0) return;
    // the ring starts with the window's first tokens (drafted ones prefetched one by one): read the rest
    if (have < n_tokens) impl_->ring_issue(rows + have * PLE_N_HEADS, n_tokens - have);
}

void PleTable::close() {
    wait_prefetches();
    impl_->reader.close();
    impl_->pending = false;
    impl_->locked = false;   // the unmap below releases the lock
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->rb = ple_row_bytes();
    impl_->fmt = PleFormat::IQ4_NL;
    impl_->exl3_k = 0;
    impl_->fp8.clear();
    impl_->fp8_readers.clear();
    impl_->fp8_direct = false;
    impl_->fp8_scale = 1.0f;
    impl_->consts = ple_artifact_consts();
    std::memset(impl_->exl3_bias, 0, sizeof impl_->exl3_bias);
    std::memset(impl_->exl3_head0, 0, sizeof impl_->exl3_head0);
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open() || !impl_->fp8.empty(); }
bool PleTable::locked() const { return impl_->locked; }
const char* PleTable::format() const {
    return impl_->fmt == PleFormat::FP8 ? "FP8"
           : impl_->fmt == PleFormat::EXL3 ? "EXL3"
           : impl_->fmt == PleFormat::Q8_0 ? "Q8_0" : impl_->fmt == PleFormat::Q5_0 ? "Q5_0"
           : impl_->fmt == PleFormat::Q5_1 ? "Q5_1"
           : impl_->fmt == PleFormat::BF16 ? "BF16" : "IQ4_NL";
}
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out160) const {
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) ple_head_dim() * sizeof(float));
            return;
        }
        impl_->decode(raw, out160, row);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->fmt == PleFormat::FP8) {
        if (impl_->fp8_direct) {
            std::string e;
            if (!fp8_gather(&row, 1, out160, e))
                std::memset(out160, 0, (size_t) ple_head_dim() * sizeof(float));
            return;
        }
        const uint8_t* p = row < impl_->n_rows ? impl_->fp8_row(row) : nullptr;
        if (p == nullptr) {
            std::memset(out160, 0, (size_t) ple_head_dim() * sizeof(float));
            return;
        }
        impl_->decode(p, out160, row);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) ple_head_dim() * sizeof(float));
        return;
    }
    impl_->decode(impl_->data + (size_t) row * impl_->rb, out160, row);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    wait_prefetches();
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (impl_->mode == PleIo::Direct) {
            if (impl_->pending) return false;              // one token in flight per table
            std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
            impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
            impl_->pending = true;
            return true;
        }
        std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
        impl_->pending = true;
    }
    if (!impl_->locked && impl_->data)
        basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    basalt::ngram::PleReader::Ticket t;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
        impl_->pending = false;
        t = impl_->ticket;
    }
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(t, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->decode(impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * ple_head_dim(), impl_->rows[h]);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    if (impl_->fp8_direct) return fp8_gather(impl_->rows, PLE_N_HEADS, out2560, err);
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * ple_head_dim());
    return true;
}

// `out` may be null: the rows are fetched (and land in the readers' row caches) but not decoded, which is what
// `warm_rows` wants.  Rows no segment holds decode to zeros, the mapped path's behaviour.
bool PleTable::fp8_gather(const uint32_t* rows, size_t n_rows, float* out, std::string& err) const {
    const size_t nseg = impl_->fp8_readers.size();
    std::vector<std::vector<uint32_t>> vals(nseg), pos(nseg);
    for (size_t i = 0; i < n_rows; ++i) {
        const uint64_t r = rows[i];
        int s = -1;
        for (size_t j = 0; j < nseg; ++j)
            if (r >= impl_->fp8[j].row0 && r - impl_->fp8[j].row0 < impl_->fp8[j].rows) { s = (int) j; break; }
        if (s < 0) {
            if (out) std::memset(out + i * ple_head_dim(), 0, (size_t) ple_head_dim() * sizeof(float));
            continue;
        }
        // segment-local: each reader's table_offset is its segment's byte offset and its n_rows the segment's
        vals[s].push_back((uint32_t) (r - impl_->fp8[s].row0));
        pos[s].push_back((uint32_t) i);
    }
    // Every segment's request goes out before any is collected: the readers run concurrently, so the drive sees
    // the whole table's page reads at once (each reader keeps its configured share in flight) instead of one
    // segment at a time.  `issue` only plans and queues; it never blocks on I/O.
    std::vector<std::vector<uint8_t>> raws(nseg);
    std::vector<basalt::ngram::PleReader::Ticket> tickets(nseg);
    std::vector<char> issued(nseg, 0);
    for (size_t s = 0; s < nseg; ++s) {
        if (vals[s].empty()) continue;
        raws[s].resize(vals[s].size() * impl_->rb);
        tickets[s] = impl_->fp8_readers[s]->issue(vals[s].data(), vals[s].size(), raws[s].data());
        issued[s] = 1;
    }
    for (size_t s = 0; s < nseg; ++s) {
        if (!issued[s]) continue;
        if (!impl_->fp8_readers[s]->collect(tickets[s], err)) return false;
        if (out == nullptr) continue;   // warming: the fetch filled the cache, the values are not needed
        for (size_t j = 0; j < vals[s].size(); ++j)
            // the decode sees the table's row index, not the segment-local one the reader asked for
            impl_->decode(raws[s].data() + j * impl_->rb, out + (size_t) pos[s][j] * ple_head_dim(), rows[pos[s][j]]);
    }
    impl_->bytes_read += (uint64_t) n_rows * impl_->rb;
    return true;
}

bool PleTable::gather_rows(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        // own ticket and own buffer: nothing here touches the decode path's ring or single-token slot
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i) impl_->decode(raw.data() + i * impl_->rb, out + i * ple_head_dim(), rows[i]);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    if (impl_->fp8_direct) return fp8_gather(rows, n, out, err);
    constexpr size_t kStep = 256;
    for (size_t i0 = 0; i0 < n; i0 += kStep) {
        const size_t k = std::min(kStep, n - i0);
        if (!impl_->locked && impl_->data) basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows + i0, k);
        for (size_t j = 0; j < k; ++j) {
            const size_t i = i0 + j;
            read_row(rows[i], out + i * ple_head_dim());
        }
    }
    return true;
}

bool PleTable::warm_rows(const uint32_t* rows, size_t n_tokens, std::string& err) {
    if (impl_->mode != PleIo::Direct) {
        if (impl_->fp8_direct) return fp8_gather(rows, n_tokens * (size_t) PLE_N_HEADS, nullptr, err);  // no decode
        return true;
    }
    std::vector<uint8_t> raw(n_tokens * (size_t) PLE_N_HEADS * impl_->rb);
    return impl_->reader.collect(impl_->reader.issue(rows, n_tokens * (size_t) PLE_N_HEADS, raw.data()), err);
}

uint64_t PleTable::cache_rows() const {
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) return impl_->reader.cache_capacity();
    uint64_t total = 0;
    for (const auto& rd : impl_->fp8_readers) total += rd->cache_capacity();
    return total;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode != PleIo::Direct) {
        if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
        return gather_rows(rows, n_tokens, out, err);
    }
    // Fast path: the requested tokens are exactly the in-flight prefetches, so collect those instead of issuing
    // a second request. The tickets are claimed under the lock and collected outside it.
    basalt::ngram::PleReader::Ticket claimed[Impl::kMaxPrefetch];
    size_t n_claimed = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->ring_mu);
        if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
        if (impl_->n_prefetch >= n_tokens &&
            std::memcmp(impl_->prefetch_keys, rows, n_tokens * PLE_N_HEADS * sizeof(uint32_t)) == 0) {
            n_claimed = impl_->n_tickets;
            std::memcpy(claimed, impl_->prefetch_tickets, n_claimed * sizeof(claimed[0]));
            impl_->n_prefetch = 0;
            impl_->n_tickets = 0;
        }
    }
    if (n_claimed > 0) {
        bool ok = true;
        for (size_t i = 0; i < n_claimed; ++i) ok = impl_->reader.collect(claimed[i], err) && ok;
        if (!ok) return false;
        for (size_t i = 0; i < n; ++i)
            impl_->decode(impl_->prefetch_raw + i * impl_->rb, out + i * ple_head_dim(), impl_->prefetch_keys[i]);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    wait_prefetches();
    return gather_rows(rows, n_tokens, out, err);
}

void PleTable::set_injected_delay_us(double us) {
    impl_->reader.set_injected_delay_us(us);
    for (const auto& rd : impl_->fp8_readers) rd->set_injected_delay_us(us);
}
void PleTable::rearm_keepalive() {
    impl_->reader.rearm_keepalive();
    for (const auto& rd : impl_->fp8_readers) rd->rearm_keepalive();
}

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const basalt::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            basalt::log::error("basalt", "PleTable::gather: %s", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) ng_n_embd() * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS ================================
    //
    // **THIS COSTS MILLISECONDS PER TOKEN.**  The table is 320,001,536 rows of `ple_row_bytes()` = 90 B in a 26.8 GB
    // mapping, so the sixteen rows a token needs are 1,440 B.  That is not bandwidth, it is latency: sixteen reads
    // into sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and the table is not in
    // the OS cache when the expert arena competes for RAM.  Sixteen serial NVMe reads add up to milliseconds.
    //
    // A prefetch issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    if (impl_->fp8_direct) {
        // the FP8 rows go through the segment readers, which fetch the sixteen in parallel across the files
        std::string err;
        if (!fp8_gather(rows16, PLE_N_HEADS, out2560, err)) {
            basalt::log::error("basalt", "PleTable::gather: %s", err.empty() ? "a row read failed" : err.c_str());
            std::memset(out2560, 0, (size_t) ng_n_embd() * sizeof(float));
        }
        return;
    }
    if (!impl_->locked && impl_->data)
        basalt::ngram::prefetch_mapped_rows(impl_->data, impl_->n_rows, impl_->rb, rows16, PLE_N_HEADS);
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * ple_head_dim());
}

}  // namespace basalt::kernels
