// tests/models/qwen4exp/next/formats_test.cpp - a model of four layers with random weights, in the formats packs come in:
// its windows and its prompt chunks against each other, and both against the same weights in 16 and 8 bits (GPU).
//
// Windows multiply 8-bit blocks of their inputs and chunks 16-bit values, so equal programs differ by those roundings alone;
// a matrix read in the wrong order or from the wrong place moves the streams by their own size.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/fp8block.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "models/qwen4exp/next/calc/memory.hpp"
#include "models/qwen4exp/next/calc/read.hpp"
#include "models/qwen4exp/next/calc/settings.hpp"
#include "models/qwen4exp/next/calc/weights.hpp"
#include "models/qwen4exp/next/calc/window.hpp"
#include "models/qwen4exp/next/data/streams.hpp"
#include "next/act/device.hpp"
#include "next/calc/memory.hpp"
#include "next/calc/program.hpp"
#include "next/calc/read_plan.hpp"
#include "tiny.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace basalt;
using namespace basalt::qwen4exp;

namespace {

constexpr int kLayers = 4, kBlobs = 8, kRows = 48, kVocab = 1024;   // an expert's weights are one of kBlobs sets

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "  ok" : "FAIL", what.c_str());
}

template <class F>
void on_all_cores(int64_t n, F&& each) {
    const int64_t workers = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 24);
    std::vector<std::thread> list;
    for (int64_t w = 0; w < workers; ++w)
        list.emplace_back([&, w] { for (int64_t i = n * w / workers; i < n * (w + 1) / workers; ++i) each(i); });
    for (std::thread& t : list) t.join();
}

// ---- weights: a matrix's values depend on its name alone, whatever its format

std::vector<float> normal(const std::string& name, int64_t rows, int64_t cols, float mean, float sd) {
    std::vector<float> v((size_t) (rows * cols));
    const size_t seed = std::hash<std::string>{}(name);
    on_all_cores(rows, [&](int64_t r) {
        std::minstd_rand rng((unsigned) (seed ^ (size_t) (r * 0x9e3779b97f4a7c15ull)) | 1u);
        std::normal_distribution<float> d(mean, sd);
        for (int64_t c = 0; c < cols; ++c) v[(size_t) (r * cols + c)] = d(rng);
    });
    return v;
}
uint16_t half_of(int type, float x) { return type == kTypeF16 ? bk::f16_from_f32(x) : (uint16_t) (std::bit_cast<uint32_t>(x) >> 16); }

/// `v` [rows][cols] as the pack holds a matrix of `type`.
void encode(const std::vector<float>& v, int type, int64_t rows, int64_t cols, uint8_t* to) {
    const size_t row = type == kTypeF32 ? (size_t) cols * 4 : is_plain16(type) ? (size_t) cols * 2 : ggml_row_size((ggml_type) type, cols);
    on_all_cores(rows, [&](int64_t r) {
        const float* const from = v.data() + r * cols;
        uint8_t* const at = to + (size_t) r * row;
        if (type == kTypeF32) std::memcpy(at, from, row);
        else if (!is_plain16(type)) (void) ggml_quantize_chunk((ggml_type) type, from, at, 0, 1, cols);
        else for (int64_t c = 0; c < cols; ++c) reinterpret_cast<uint16_t*>(at)[c] = half_of(type, from[c]);
    });
}
/// As 8-bit codes and a 16-bit scale for each 32 of a row.
void encode_mix(const std::vector<float>& v, int64_t rows, int64_t cols, uint8_t* to) {
    const int64_t srow = (cols / 32 + 7) / 8 * 8;
    auto* const scales = reinterpret_cast<uint16_t*>(to + rows * cols);
    on_all_cores(rows, [&](int64_t r) {
        for (int64_t g = 0; g < cols / 32; ++g) {
            const float* const x = v.data() + r * cols + g * 32;
            const float most = std::abs(*std::max_element(x, x + 32, [](float a, float b) { return std::abs(a) < std::abs(b); }));
            const uint16_t half = bk::f16_from_f32(most / 127);
            const float scale = bk::f32_from_f16(half);
            scales[r * srow + g] = half;
            for (int i = 0; i < 32; ++i) to[r * cols + g * 32 + i] = (uint8_t) (int8_t) std::clamp(std::round(x[i] / scale), -127.f, 127.f);
        }
    });
}
/// As FP8 codes with a scale for each 128 x 128 block.
void encode_fp8(const std::vector<float>& v, int64_t rows, int64_t cols, uint8_t* codes, float* scales) {
    std::vector<float> values;
    for (int c = 0; c < 0x7f; ++c) values.push_back(bk::fp8b::e4m3_value((uint8_t) c));
    const int64_t across = cols / 128;
    on_all_cores(rows / 128 * across, [&](int64_t b) {
        const int64_t r0 = b / across * 128, c0 = b % across * 128;
        float most = 0;
        for (int64_t i = 0; i < 128 * 128; ++i) most = std::max(most, std::abs(v[(size_t) ((r0 + i / 128) * cols + c0 + i % 128)]));
        scales[b] = most / values.back();
        for (int64_t i = 0; i < 128 * 128; ++i) {
            const int64_t at = (r0 + i / 128) * cols + c0 + i % 128;
            const float x = std::abs(v[(size_t) at]) / scales[b];
            auto up = std::min(std::lower_bound(values.begin(), values.end(), x), values.end() - 1);
            if (up != values.begin() && x - *(up - 1) < *up - x) --up;
            codes[at] = (uint8_t) ((up - values.begin()) | (v[(size_t) at] < 0 ? 0x80 : 0));
        }
    });
}

/// The expert `e` in the form `f`.
std::vector<uint8_t> expert(const bk::cpu::NativeFmt& f, int e) {
    std::vector<uint8_t> blob(f.bytes);
    const int64_t H = f.n_embd, FF = f.n_ff;
    const std::string name = "expert " + std::to_string(e);
    std::vector<float> gate = normal(name + " gate", FF, H, 0, 1 / std::sqrt((float) H)), up = normal(name + " up", FF, H, 0, 1 / std::sqrt((float) H));
    std::vector<float> down = normal(name + " down", H, FF, 0, 1 / std::sqrt((float) FF));
    if (f.fp8) {
        auto* const scales = reinterpret_cast<float*>(blob.data() + 3 * H * FF);
        const int64_t grid = H / 128 * (FF / 128);
        encode_fp8(gate, FF, H, blob.data(), scales), encode_fp8(up, FF, H, blob.data() + f.up_off, scales + grid);
        encode_fp8(down, H, FF, blob.data() + f.down_off, scales + 2 * grid);
        return blob;
    }
    if (f.tail > 0) {   // the blocks hold large values, the tail's scales bring them back
        const float scales[4] = {4e-5f, 5e-5f, 9e-5f, 0.f};
        for (float& x : gate) x /= scales[0];
        for (float& x : up) x /= scales[1];
        for (float& x : down) x /= scales[2];
        std::memcpy(blob.data() + f.bytes - f.tail, scales, sizeof scales);
    }
    encode(gate, f.gu_type, FF, H, blob.data()), encode(up, f.up_type, FF, H, blob.data() + f.up_off), encode(down, f.d_type, H, FF, blob.data() + f.down_off);
    return blob;
}

// ---- the model on the card

struct Case {
    const char* name;
    int shape;
    tiny::Forms forms;
    int gate, up, down;   ///< the experts'
    float beside_plain;   ///< how far its streams may be from those of the plain weights
};

struct Model {
    Pack pack;
    Settings set;
    WeightPlan plan;
    next::Region weights, blobs;
    std::vector<uint64_t> blob_at;
};

Pack pack_of(const Case& t) {
    const Shape& shape = models::qwen4exp::kShapes[t.shape];
    bk::cpu::ExpertLayout l;
    std::string err;
    bk::cpu::NativeFmt f;
    if (!bk::cpu::native_fmt(t.gate, t.down, shape.embd, shape.ff, f, err, 0.f, t.up)) check(false, err);
    l.native = true, l.n_layers = shape.layers, l.n_expert = shape.ne, l.max_blob = f.bytes, l.fmt.assign((size_t) shape.layers, f);
    Pack p = tiny::read(tiny::keys(shape), tiny::trunk(shape, t.forms, kVocab), l);
    if (!p.error.empty()) return p;
    p.spec.layers.resize(kLayers), p.spec.expert_fmt.resize(kLayers);
    p.spec.attn_layers = 1, p.spec.delta_layers = kLayers - 1;
    return p;
}

std::vector<uint8_t> content(const Pack& pack, const Placed& t) {
    std::vector<uint8_t> bytes(t.bytes);
    const auto sd = [&](int64_t cols) { return (t.name.find("ffn_gate_inp.") != std::string::npos ? 5.f : 1.f) / std::sqrt((float) cols); };
    if (t.mix) {
        const MixEntry& m = pack.mixes.at(t.name);
        encode_mix(normal(t.name, m.rows, m.cols, 0, sd(m.cols)), m.rows, m.cols, bytes.data());
        return bytes;
    }
    const Tensor& m = pack.tensors.at(t.name);
    if (t.widen == Widen::None) {
        const int64_t rows = m.rows * (int64_t) t.bytes / (int64_t) matrix_bytes(m.type, m.rows, m.cols);   // (fewer: the embedding's first)
        encode(normal(t.name, rows, m.cols, 0, t.name.starts_with("token_embd") ? 1 : sd(m.cols)), m.type, rows, m.cols, bytes.data());
        return bytes;
    }
    const bool gain = t.name.find("norm") != std::string::npos;
    std::vector<float> v = normal(t.name, m.rows, m.cols, gain ? 1 : 0, gain ? 0.1f : 0.5f);
    if (t.widen == Widen::NegExp) for (float& x : v) x = -std::exp(x);
    encode(v, kTypeF32, m.rows, m.cols, bytes.data());
    return bytes;
}

bool make(const Case& t, Model& m) {
    models::qwen4exp::active_shape_index_ref() = t.shape;
    m.pack = pack_of(t);
    if (!m.pack.error.empty()) return check(false, m.pack.error), false;
    const Spec& s = m.pack.spec;
    Flags f;
    f.max_context = 1024, f.kv = "int8", f.spec = 4;
    m.set = read_flags(f, s);
    next::Cursor card, ram;
    m.plan = place_weights(m.pack, false, card, ram);
    for (const std::string& why : {m.set.refusal, m.plan.error, window_refusal(s)})
        if (!why.empty()) return check(false, why), false;
    const uint64_t rows_at = next::round_up(card.at, 4096);   // (the embedding too is on the card)
    m.weights = next::Region::on_card(rows_at + ram.at, "the weights");
    card.at = m.weights.at(), ram.at = m.weights.at() + rows_at;
    m.plan = place_weights(m.pack, false, card, ram);
    for (const Placed& p : m.plan.tensors) {
        const std::vector<uint8_t> bytes = content(m.pack, p);
        next::check(cudaMemcpy(p.to, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "a weight's copy");
    }
    const uint64_t stride = next::round_up(s.max_blob, 4096);
    m.blobs = next::Region::on_card(kBlobs * stride, "the experts");
    for (int e = 0; e < kBlobs; ++e) {
        const std::vector<uint8_t> blob = expert(s.expert_fmt[0], e);
        m.blob_at.push_back((uint64_t) e * stride);
        next::check(cudaMemcpy(m.blobs.as() + m.blob_at.back(), blob.data(), blob.size(), cudaMemcpyHostToDevice), "an expert's copy");
    }
    return true;
}

// ---- its conversation

struct Text {
    std::vector<int32_t> tokens;
    std::vector<float> ngrams;   ///< [row][width]
};
Text text_of(const Spec& s) {
    Text t{{}, normal("n-grams", kRows + 1, s.width, 0, 0.1f)};
    std::minstd_rand rng(7);
    for (int i = 0; i <= kRows; ++i) t.tokens.push_back((int32_t) (rng() % kVocab));
    return t;
}
struct Rows {
    std::vector<float> streams, logits;   ///< of every row; of the last one
};

class Talk {
public:
    Talk(next::Device& card, const Model& m) : card_(card), m_(m), s_(m.pack.spec), set_(m.set) {
        const auto lay = [&](next::Cursor& c) {
            work_ = lay_work(s_, set_, c), tables_ = lay_tables(s_, set_, kBlobs, 0, c), read_ = lay_read(s_, set_, kRows, kRows, false, c);
        };
        const uint64_t bytes = next::measure(lay);
        const GrowingArrays g = cache_arrays(s_, set_);
        const int64_t pages = work_.state.cells / attention_shapes(s_).page_size;
        std::vector<uint64_t> sizes;
        for (size_t i = 0; i < g.page.size(); ++i) sizes.push_back(next::round_up((uint64_t) pages * g.page[i] + g.past[i], 4096));
        region_ = next::Region::on_card(bytes + 4096 + std::accumulate(sizes.begin(), sizes.end(), uint64_t{0}), "the conversation");
        zero(region_);
        next::Cursor c{region_.at()};
        lay(c);
        c.at = next::round_up(c.at, 4096);
        std::vector<uint8_t*> at;
        for (const uint64_t n : sizes) at.push_back(reinterpret_cast<uint8_t*>(c.at)), c.at += n;
        work_.state = bind_caches(std::move(work_.state), set_, at);
        fill_tables(pages);

        const auto lay_host = [&](next::Cursor& h) { io_ = lay_exchange(s_, set_, h), read_io_ = lay_read_exchange(s_, kRows, h); };
        mapped_ = next::Region::on_host(next::measure(lay_host), next::Host::Mapped, "the exchange");
        std::memset(mapped_.as(), 0, mapped_.bytes());
        next::Cursor h{mapped_.at()};
        lay_host(h);
        *io_.done = 1u << 20, *io_.ngram_in = 1;   // the card has every expert, so no layer waits for the CPU
        if (!bk::gdn_commit_lazy_none(work_.records.claims)) throw next::Failure("the commits' counters could not be set");
        if (!bk::row_blas_open(blas_, err_)) throw next::Failure(err_);
        bk::row_blas_work(blas_, read_.blas.work, read_.blas.work_bytes);
        read_.blas = blas_;
    }
    ~Talk() { bk::row_blas_close(blas_); }

    /// The text's rows [pos, end) in windows of one row, two, and so on up to the most.
    Rows windows(const Text& t, int pos, int end) {
        Rows out;
        for (int rows = 1; pos < end; pos += rows, rows = rows % set_.rows + 1) {
            rows = std::min(rows, end - pos);
            const std::vector<int32_t> tokens(t.tokens.begin() + pos, t.tokens.begin() + pos + rows);
            std::vector<int32_t> rotary((size_t) rows);
            std::iota(rotary.begin(), rotary.end(), pos);
            const WindowInputs in = window_inputs(s_, set_.rows, tokens, pos, rotary);
            put(io_.tokens, in.tokens), put(io_.step, in.step), put(io_.pos, in.pos);
            std::copy_n(t.ngrams.begin() + (std::ptrdiff_t) pos * s_.width, (size_t) rows * (size_t) s_.width, io_.ngram);
            card_.run(window_program(card(), work_.window, rows));
            card_.finish_all();
            take(out.streams, work_.window.streams, rows * s_.hyper());
            out.logits.clear();
            take(out.logits, work_.window.logits + (int64_t) (rows - 1) * s_.vocab, s_.vocab);
            put(io_.commit, commit_words(rows, pos, set_.rows, ++commits_));
            card_.run(commit_program(card()));
            card_.run(late_commit_program(card()));
            card_.finish_all();
        }
        return out;
    }

    /// The text's first `rows` rows as a prompt's chunk.
    Rows chunk(const Text& t, int rows) {
        const Card c = card();
        const ReadInputs in = read_inputs(s_, t.tokens.data(), rows, t.tokens[(size_t) rows], 0);
        card_.upload(read_.tokens, in.tokens.data(), in.tokens.size() * 4), card_.upload(read_.step, in.step.data(), in.step.size() * 4);
        const ChunkAt at{rows, 0, 0, 0, next::stretches(0, rows, {})};
        const next::Region ngrams = next::Region::on_host(t.ngrams.size() * 4, next::Host::Pinned, "the n-gram rows");
        std::copy(t.ngrams.begin(), t.ngrams.end(), ngrams.as<float>());
        card_.run(embed_program(c, read_, at, {}));
        for (int l = 0; l < kLayers; ++l) {
            if (s_.layers[(size_t) l].ngram) card_.run(ngram_program(c, read_, at, 0, rows, ngrams.as<float>()));
            card_.run(mixer_program(c, read_, read_io_, at, l, l > 0 && norms_next(m_.plan.at, l - 1)));
            card_.reach(kRouted);
            const std::vector<ExpertRows> list = rows_by_expert(read_io_.ids, rows, s_.used, s_.experts, read_io_.pair_at, read_io_.row_of);
            std::vector<uint64_t> blobs;
            for (const ExpertRows& e : list) blobs.push_back(m_.blobs.at() + m_.blob_at[(size_t) (e.expert % kBlobs)]);
            write_list(list, blobs, read_io_.first_pair, read_io_.blob_at);
            card_.run(order_program(s_, read_, read_io_, rows, (int) list.size()));
            for (const ExpertBatch& batch : expert_batches(list, std::vector<int64_t>(list.size(), -1), read_.batch_pairs, kExpertsTogether, 1))
                card_.run(batch_program(c, read_, l, rows, list, batch, blobs));
            card_.run(update_program(c, read_, at, l, norms_next(m_.plan.at, l)));
            card_.finish_all();
        }
        Rows out;
        take(out.streams, read_.streams[0], rows * s_.hyper());
        return out;
    }

private:
    Card card() const { return {s_, m_.plan.at, work_.state, work_.records, tables_, io_, set_.rope, set_.routes, 46, false}; }
    template <class T>
    static void put(T* to, const std::vector<T>& from) { std::copy(from.begin(), from.end(), to); }
    void zero(const next::Region& r) {
        next::Program p;
        next::on(p).fill(r.as(), 0, r.bytes());
        card_.run(p);
        card_.finish_all();
    }
    void take(std::vector<float>& to, const float* from, int64_t n) {
        const size_t had = to.size();
        to.resize(had + (size_t) n);
        next::check(cudaMemcpy(to.data() + had, from, (size_t) n * 4, cudaMemcpyDeviceToHost), "the rows' copy");
    }
    template <class T>
    void upload(const T* to, const std::vector<T>& from) { card_.upload(const_cast<T*>(to), from.data(), from.size() * sizeof(T)); }

    void fill_tables(int64_t pages) {
        std::vector<int32_t> page((size_t) pages), slot;
        std::iota(page.begin(), page.end(), 0);
        std::vector<unsigned long long> at, offsets(m_.blob_at.begin(), m_.blob_at.end());
        for (int i = 0; i < kLayers * s_.experts; ++i) slot.push_back(i % s_.experts % kBlobs), at.push_back(m_.blobs.at() + m_.blob_at[(size_t) slot.back()]);
        upload(work_.state.pages, page), upload(tables_.slot, slot), upload(tables_.card, at), upload(tables_.slot_at, offsets);
        tables_.slots = m_.blobs.as();
        const auto n = (size_t) (work_.state.cells * attention_shapes(s_).n_rot / 2);
        std::vector<float> cos(n), sin(n);
        bk::build_rope_table((int) attention_shapes(s_).n_rot, set_.rope, (int) work_.state.cells, cos.data(), sin.data());
        upload(work_.state.cos, cos), upload(work_.state.sin, sin);
        card_.finish_all();
    }

    next::Device& card_;
    const Model& m_;
    const Spec& s_;
    const Settings& set_;
    Work work_;
    ExpertTables tables_;
    Exchange io_;
    ReadBuffers read_;
    ReadExchange read_io_;
    next::Region region_, mapped_;
    bk::RowBlas blas_;
    std::string err_;
    int32_t commits_ = 0;
};

/// The largest distance of a row from its counterpart, as a part of its length.
float apart(const std::vector<float>& a, const std::vector<float>& b, int64_t width) {
    if (a.size() != b.size() || a.empty()) return INFINITY;
    double most = 0;
    for (size_t r = 0; r < a.size(); r += (size_t) width) {
        double d = 0, n = 0;
        for (size_t i = r; i < r + (size_t) width; ++i) d += ((double) a[i] - b[i]) * ((double) a[i] - b[i]), n += (double) b[i] * b[i];
        const double part = std::sqrt(d / n);
        if (!(part <= most)) most = part;   // (NaN stays)
    }
    return (float) most;
}

void run(next::Device& card, const Case& t, Rows& plain, float beside) {
    std::printf("%s\n", t.name);
    Model m;
    if (!make(t, m)) return;
    const Spec& s = m.pack.spec;
    bk::rope_scaling_set(m.set.rope);
    const Text text = text_of(s);
    Rows stepped, after, chunk, next;
    {
        Talk talk(card, m);
        stepped = talk.windows(text, 0, kRows), after = talk.windows(text, kRows, kRows + 1);
    }
    {
        Talk talk(card, m);
        chunk = talk.chunk(text, kRows), next = talk.windows(text, kRows, kRows + 1);
    }
    const auto close = [&](const std::vector<float>& a, const std::vector<float>& b, int64_t width, float most, const char* what) {
        const float d = apart(a, b, width);
        check(d <= most, std::string(what) + ": " + std::to_string(d) + " (at most " + std::to_string(most) + ")");
    };
    close(chunk.streams, stepped.streams, s.hyper(), beside, "a chunk's streams beside the windows'");
    close(next.streams, after.streams, s.hyper(), beside, "a window's after the chunk beside one after windows");
    if (plain.streams.empty()) plain = chunk, plain.logits = after.logits;
    close(chunk.streams, plain.streams, s.hyper(), t.beside_plain, "beside the plain weights'");
    close(after.logits, plain.logits, s.vocab, t.beside_plain, "the head beside the plain one");
}

}  // namespace

int main() {
    constexpr int Q8 = GGML_TYPE_Q8_0, Q6 = GGML_TYPE_Q6_K, Q5 = GGML_TYPE_Q5_K, Q4 = GGML_TYPE_Q4_K, F16 = kTypeF16, BF = kTypeBf16, FP8 = bk::fp8b::kExpertType;
    constexpr int kFlash = models::qwen4exp::kFlashShape, kA3b = models::qwen4exp::kA3bShape;
    next::Device card({kStreamCount, kEventCount, {kShared, kRing, kKeys, kValues, kIndex, kStage}, {}, true});
    bk::fused_gr_check();
    bk::hc_fused_init(), bk::hc_fused_init(models::qwen4exp::kA3b.embd);
    bk::wait_abort_init();
    bk::mrope_table_set(nullptr);
    Rows plain[2];
    const Case cases[] = {
        {"2560 wide: F16, Q8_0 experts", kFlash, {F16, F16, F16, BF, F16}, Q8, Q8, Q8, 0},
        {"2560 wide: Q8_0", kFlash, {Q8, F16, Q8, Q8, Q8}, Q8, Q8, Q8, 0.03f},
        {"2560 wide: Q4_K, Q5_K head, Q4_K/Q5_1 experts", kFlash, {Q4, F16, Q5, BF, Q8}, Q4, Q4, GGML_TYPE_Q5_1, 0.25f},
        {"2560 wide: Q6_K, Q5_K/Q8_0 experts", kFlash, {Q6, F16, Q6, Q6, Q8}, Q5, Q5, Q8, 0.1f},
        {"2048 wide: BF16, Q8_0 experts", kA3b, {BF, BF, BF, BF, BF}, Q8, Q8, Q8, 0},
        {"2048 wide: BF16, FP8 experts", kA3b, {BF, BF, BF, BF, BF}, FP8, FP8, FP8, 0.03f},
        {"2048 wide: Q6_K, NVFP4 experts", kA3b, {Q6, BF, Q8, Q8, Q6}, GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, 0.1f},
    };
    for (const Case& t : cases) {
        try {
            run(card, t, plain[t.shape], 0.03f);
        } catch (const std::exception& e) {
            check(false, e.what());
        }
    }
    std::printf(failures == 0 ? "formats: ok\n" : "formats: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
