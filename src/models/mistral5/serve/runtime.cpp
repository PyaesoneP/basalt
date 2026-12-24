// src/models/mistral5/serve/runtime.cpp - Mistral 5's server over the shared serving loop (program/serve): one session,
// its windows drafted by the MTP block, the conversation's turns continued through the running state's checkpoints.
// From the removed shared session engine (program/serve/session_engine.cpp), on the model's own session.
#include "models/mistral5/serve/runtime.hpp"

#include "../../../program/serve/decode_loop.hpp"
#include "../../../program/serve/state.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/protocol.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/serve/shared_names.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/vision.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace basalt::models::mistral5 {
namespace {

using Clock = std::chrono::steady_clock;

class M5Runtime final : public Runtime {
public:
    M5Runtime(program::CommonOptions& options, core::ModelFile& file, std::string& error, Mistral5Model& m, Session& s)
        : Runtime(options, file, error, vocab_n_, vocab_), m_(m), s_(s), vocab_n_(m.geo().n_vocab) {}

    int init_before_input() override {
        policy.emplace(s_.max_window());
        if (o.image_pad_id < 0) o.image_pad_id = m_.geo().v_img;   // a GENI prompt's picture rows: [IMG]
        conversations.emplace(0, 0);   // no RAM tier of other conversations: the session's own and its checkpoints
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
                !core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
                !program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                   std::string_view((const char*) tj.data(), tj.size()), (size_t) n_vocab,
                                                   ends, pv, gerr)) {
                basalt::log::error("basalt serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        return 0;
    }
    int init_after_input() override {
        if (!reserve_checkpoints()) return 1;
        if (o.vision_in_engine) {   // --vision: the tower reads its weights from the pack per picture
            std::string e;
            vision_ = std::make_unique<VisionEncoder>(m_);
            if (!vision_->init(e) || cudaStreamCreateWithFlags(&enc_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                basalt::log::error("basalt serve", "--vision: %s", e.empty() ? "cannot create the encoder's stream" : e.c_str());
                return 1;
            }
        }
        start_guard();
        std::printf("INFO kv=%s experts=cpu\n", m_.kv_fmt() == KvFmt::Fp8 ? "fp8" : "int8");
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=%d lookup=0 engine=" BASALT_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec, m_.drafts());
    }
    bool next_batch_window() override { return false; }
    basalt::model::ModelSession& slot_session(int) override { return s_; }
    void probe_command(const std::string&, std::string& e) override { e = "PROBE: mistral5 answers no probes"; }
    bool vram_command(const std::string&, std::string& e, bool, std::string*) override {
        e = "VRAM: mistral5 keeps no expert slots on the card yet";
        return false;
    }
    void sleep_command(bool, std::string& e) override { e = "SLEEP: mistral5 keeps no expert slots on the card yet"; }
    // --expert-profile-save at QUIT (the loan is back by then: requests return it before they end)
    void between_requests(const std::string& line) override {
        if (line == "QUIT") m_.experts()->save_profile("QUIT");
    }
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    int64_t disk_min_tokens() const override { return INT64_MAX; }
    size_t spill_to_disk(bool, size_t) override { return 0; }
    bool park_idle_engine(std::string&) override { return false; }
    LookupCounts lookup_counts() override {
        // the card's pairs are its hits; the rest the CPU computes from RAM or the pack
        return {m_.experts()->card_pairs(), m_.experts()->lookups(), 0, 0};
    }
    // the outgoing conversation is dropped: only the session's own continues
    bool park_current(size_t, int64_t) override {
        ckd_finish();
        return true;
    }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string& e) override { e = "this model's slots copy no cells"; return false; }
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override {
        if (b == 0) return true;
        e = "this model's slots copy no cells";
        return false;
    }
    bool slots_share_cells() const override { return false; }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return false; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
        if (o.prompt_cache <= 0 || to < 1) return true;
        ckd_finish();
        if (touch_check(to, source)) return true;
        const std::vector<int32_t> ids(prompt.begin(), prompt.begin() + to);
        ConvCheckpoint c;
        if (!capture_check(s_, to, source, ids.data(), imgs_below(req_imgs, to), c)) return false;
        keep_check(std::move(c));
        return true;
    }
    /// A checkpoint's running state back into the session.
    basalt::model::Result restore_running_from(const core::CheckpointBytes& from, int64_t pos) {
        core::RunningState rs;
        if (const basalt::model::Result r = s_.running_state(pos, false, rs); !r.ok()) return r;
        if (from.size() != rs.bytes()) return {basalt::model::Status::Error, "a checkpoint's running state has the wrong size"};
        std::string e;
        if (!ckd.restore({{from.data() + rs.head.size(), rs.regions}}, (cudaStream_t) rs.stream, e))
            return {basalt::model::Status::Error, e};
        return s_.running_restored(pos);
    }
    bool reserve_checkpoints() {
        if (o.prompt_cache <= 0) return true;
        const size_t bytes = s_.running_bytes();
        check_pool = program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes, o.prompt_cache, 0);
        check_bytes = bytes;
        if (check_pool == 0) {
            basalt::log::error("basalt serve", "--checkpoint-pool-mib %lld fits fewer than two checkpoints of this model "
                               "(%zu MiB each): raise it, or turn checkpoints off with --prompt-cache 0",
                               (long long) o.checkpoint_pool_mib, (bytes + (1u << 20) - 1) >> 20);
            return false;
        }
        if (!core::CheckpointBytes::allocator_type::reserve(bytes, check_pool + 1, &core::kCheckpointPin))
            basalt::log::warn("basalt serve", "checkpoint blocks not reserved: out of host memory");
        else
            basalt::log::info("basalt serve", "checkpoint pool: %zu checkpoints of %.1f MiB and one for a save, %.0f MiB page-locked",
                              check_pool, (double) bytes / 1048576.0, (double) bytes * (double) (check_pool + 1) / 1048576.0);
        if (std::string e; !ckd.reserve(bytes, e)) basalt::log::warn("basalt serve", "deferred checkpoint copy off: %s", e.c_str());
        return true;
    }

    Session& session() { return s_; }
    Mistral5Model& model() { return m_; }
    /// A GENI request's picture rows: the records of `path` laid on the runs of the picture token in ids[0, n).
    bool place_pictures(const std::string& path, const int64_t* ids, int64_t n, std::string& e);
    void clear_pictures() {
        pictures_.clear();
        picture_rows_.clear();
        s_.set_pictures(nullptr);
    }
    /// The windows' policy (basalt/spec/draft_policy.hpp): learns this machine's round times and the drafter's acceptance.
    std::optional<basalt::spec::DraftPolicy> policy;

private:
    Mistral5Model& m_;
    Session& s_;
    int64_t vocab_n_ = 0;
    std::optional<program::grammar::PackVocab> vocab_;
    std::unique_ptr<VisionEncoder> vision_;
    cudaStream_t enc_stream_ = nullptr;
    std::vector<float> picture_rows_;         // a GENI request's records' rows
    std::vector<const float*> pictures_;      // by position: its row, null for a token
};

// ---- ENC <image> <out> [<image> <out> ...] (--vision), between requests: the pictures are decoded on the host, the
// tower borrows the VRAM tier's lent slots (their experts leave the tables for the time, as for a long prompt's read)
// and encodes each picture there; the slots get their experts back after. A picture's record is its whole token block
// as the release's tokenizer writes it - each merged row then [IMG_BREAK], the last [IMG_END] - the breaks' and the end's
// rows their tokens' embeddings, so the server writes the block as that many [IMG] and the engine reads it whole. One
// reply line per picture, `ENC OK <n> <nx> <ny> <ms>` (n = nx * ny, nx the row's tokens with its break), or one
// `ENC ERR <message>`.
void M5Runtime::enc_command(const std::string& cmd) {
    const auto refuse = [](const std::string& m) {
        basalt::log::warn("basalt serve", "image encoder: refused: %s", m.c_str());
        std::printf("ENC ERR %s\n", m.c_str());
        std::fflush(stdout);
    };
    if (!vision_) return refuse("this engine was started without --vision");
    if (cmd.rfind("ENCV ", 0) == 0) return refuse("Mistral 5 reads no video");
    std::vector<std::string> words;
    {
        size_t pos = 3;
        for (;;) {
            pos = cmd.find_first_not_of(' ', pos);
            if (pos == std::string::npos) break;
            const size_t end = cmd.find(' ', pos);
            words.push_back(cmd.substr(pos, end == std::string::npos ? std::string::npos : end - pos));
            if (end == std::string::npos) break;
            pos = end;
        }
    }
    if (words.empty() || words.size() % 2 != 0) return refuse("expected: ENC <image> <output> [<image> <output> ...]");
    std::vector<vision::Image> pics(words.size() / 2);
    size_t need = 0;
    for (size_t i = 0; i < pics.size(); ++i) {
        std::vector<uint8_t> bytes;
        std::string e;
        std::FILE* f = platform::open_file_utf8(words[2 * i], "rb");
        if (f) {
            uint8_t buf[1 << 16];
            for (size_t got; (got = std::fread(buf, 1, sizeof buf, f)) > 0;) bytes.insert(bytes.end(), buf, buf + got);
            std::fclose(f);
        }
        if (bytes.empty()) return refuse("cannot read " + words[2 * i]);
        if (!decode_picture(bytes, pics[i], e)) return refuse(words[2 * i] + ": " + e);
        int gx = 0, gy = 0;
        vision_->grid(pics[i].w, pics[i].h, gx, gy);
        need = std::max(need, vision_->arena_bytes(gx, gy));
    }
    Experts& ex = *m_.experts();
    std::string e;
    const std::vector<unsigned long long> lent = ex.lend(enc_stream_, e);
    // the loan is one span: the tier's slots lie back to back
    const size_t stride = lent.size() > 1 ? (size_t) (lent[1] - lent[0]) : 0;
    bool span = lent.size() > 1;
    for (size_t i = 1; span && i < lent.size(); ++i) span = lent[i] == lent[0] + i * stride;
    const size_t bytes = span ? lent.size() * stride : 0;
    std::vector<std::string> replies;
    if (!span) e = e.empty() ? "the VRAM tier lent no span for the encoder" : e;
    else if (need > bytes)
        e = "a picture needs " + std::to_string(need >> 20) + " MiB of the card for its encode, the tier lends " +
            std::to_string(bytes >> 20);
    const Geometry& g = m_.geo();
    const int E = g.n_embd;
    std::vector<float> tok_row((size_t) E);
    const auto token_row = [&](int id) {   // a token's embedding (BF16) as fp32
        std::vector<uint16_t> b((size_t) E);
        if (const uint16_t* h = m_.embedding_host()) std::memcpy(b.data(), h + (size_t) id * E, (size_t) E * 2);
        else cudaMemcpy(b.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost);
        for (int c = 0; c < E; ++c) {
            const uint32_t u = (uint32_t) b[(size_t) c] << 16;
            std::memcpy(&tok_row[(size_t) c], &u, 4);
        }
        return tok_row;
    };
    for (size_t i = 0; e.empty() && i < pics.size(); ++i) {
        VisionEncoder::Picture pic;
        if (!vision_->encode(pics[i], (uint8_t*) lent[0], bytes, enc_stream_, pic, e)) break;
        const std::vector<float> brk = token_row(g.v_break), fin = token_row(g.v_end);
        const int32_t nx = pic.mx + 1, ny = pic.my, n = nx * ny;
        const int32_t hdr[5] = {0x31455653, n, nx, ny, E};
        std::FILE* f = platform::open_file_utf8(words[2 * i + 1], "wb");
        bool ok = f && std::fwrite(hdr, 4, 5, f) == 5;
        for (int y = 0; ok && y < pic.my; ++y) {
            ok = std::fwrite(pic.rows.data() + (size_t) y * pic.mx * E, 4, (size_t) pic.mx * E, f) == (size_t) pic.mx * E;
            const std::vector<float>& tail = y + 1 < pic.my ? brk : fin;
            ok = ok && std::fwrite(tail.data(), 4, (size_t) E, f) == (size_t) E;
        }
        if (f) ok = std::fclose(f) == 0 && ok;
        if (!ok) {
            e = "cannot write " + words[2 * i + 1];
            break;
        }
        char line[128];
        std::snprintf(line, sizeof line, "ENC OK %d %d %d %.0f", n, nx, ny, pic.ms);
        replies.push_back(line);
        basalt::log::info("basalt serve", "image encoder: %dx%d picture, %dx%d tokens with its breaks, %.0f ms", pics[i].w,
                          pics[i].h, nx, ny, pic.ms);
    }
    std::string back;
    if (!ex.give_back(enc_stream_, back) && e.empty()) e = back;
    if (!e.empty()) return refuse(e);
    for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

bool M5Runtime::place_pictures(const std::string& path, const int64_t* ids, int64_t n, std::string& e) {
    clear_pictures();
    const int E = m_.geo().n_embd;
    struct Rec { int64_t n, nx, ny; size_t off; };
    std::vector<Rec> recs;
    std::FILE* f = platform::open_file_utf8(path, "rb");
    if (!f) e = "cannot open " + path;
    while (f && e.empty()) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, 4, 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != E) {
            e = "bad embeddings file (expected basalt-vision records of width " + std::to_string(E) + ")";
            break;
        }
        const size_t off = picture_rows_.size(), cnt = (size_t) hdr[1] * E;
        picture_rows_.resize(off + cnt);
        if (std::fread(picture_rows_.data() + off, 4, cnt, f) != cnt) e = "short embeddings file";
        recs.push_back({hdr[1], hdr[2], hdr[3], off});
    }
    if (f) std::fclose(f);
    // each run of the picture token takes the next record, whole
    pictures_.assign((size_t) n, nullptr);
    size_t r = 0;
    for (int64_t i = 0; e.empty() && i < n;) {
        if (ids[i] != o.image_pad_id) {
            ++i;
            continue;
        }
        int64_t len = 0;
        while (i + len < n && ids[i + len] == o.image_pad_id) ++len;
        if (r >= recs.size() || recs[r].n != len) {
            e = "the prompt's picture " + std::to_string(r + 1) + " has " + std::to_string(len) + " tokens, its record " +
                (r < recs.size() ? std::to_string(recs[r].n) : std::string("none"));
            break;
        }
        const int64_t grid[4] = {ids[i], recs[r].n, recs[r].nx, recs[r].ny};
        uint64_t h = fnv1a(grid, sizeof grid);
        h = fnv1a(picture_rows_.data() + recs[r].off, (size_t) recs[r].n * E * 4, h);
        req_imgs.push_back({i, h});
        for (int64_t j = 0; j < len; ++j) pictures_[(size_t) (i + j)] = picture_rows_.data() + recs[r].off + (size_t) j * E;
        i += len;
        ++r;
    }
    if (e.empty() && r != recs.size()) e = "the embeddings file holds more pictures than the prompt";
    if (!e.empty()) {
        clear_pictures();
        return false;
    }
    s_.set_pictures(&pictures_);
    return true;
}

class M5Request final : public Request {
public:
    explicit M5Request(M5Runtime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    struct TierStep {
        explicit TierStep(M5Request&) {}
        void before_window(int, int, bool) {}
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
    };
    Flow decode_begin() {   // a prompt that read nothing: the caches as its position backs them
        const basalt::model::Result r = rt_.session().fit(fold_p0, true);
        if (r.ok()) return Flow::proceed;
        std::printf("ERR %s\n", r.message.c_str());
        if (r.status == basalt::model::Status::Refused) {
            basalt::log::warn("basalt serve", "%s", r.message.c_str());
            return Flow::next;
        }
        basalt::log::error("basalt serve", "%s", r.message.c_str());
        return Flow::error;
    }
    void seed_tiers() {}
    void decode_state_begin() {
        draws_ = 0;
        rounds_.fill(0);
        accepted_.fill(0);
        round_ms_.fill(0.0);
        draft_ms_ = 0.0;
        steps0_ = rt_.session().draft_steps();
        skipped0_ = rt_.session().draft_steps_skipped();
        n_draft_ = 0;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
    }
    void decode_stats_begin() {
        counts0_ = rt_.lookup_counts();
        clock0_ = rt_.model().experts()->clock();
        tokens0_ = p;
        use0_ = platform::process_use();
    }
    int max_window() const { return rt_.session().max_window(); }
    int max_verify_window() const { return std::max(1, max_window()); }
    int draft_window() {
        const int T = rt_.policy->window(conf_.data(), n_draft_);
        return (int) std::max<int64_t>(1, std::min<int64_t>({T, runtime_.o.max_context - p, rt_.session().window_room(p)}));
    }
    void lookup_window(int&, bool&, int&) {}
    void fill_drafts(int T, bool) {
        for (int i = 1; i < T; ++i) window[(size_t) i] = drafts_[(size_t) i - 1];
        own_drafts_ = true;
    }
    int before_window(int, int64_t) { return 0; }
    int32_t* history_stage() {
        history_.resize((size_t) std::max<int64_t>(max_verify_window(), n - fold_p0) * hist_n);
        return history_.data();
    }
    void upload_history(int) {}
    void mark_before_run() {}
    bool run_window(int T, int e0, int&) {
        basalt::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) && ppl == nullptr;
        d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
        if (tail_only) d.next_token = &outv[(size_t) e0];
        else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 ? history_.data() + (tail_only ? (size_t) e0 * hist_n : 0) : nullptr;
        d.history_len = hist_n;
        req_sp.counter = draws_;
        const basalt::model::Result r = rt_.session().decode_window(d);
        refused_ = r.status == basalt::model::Status::Refused;
        if (refused_) basalt::log::warn("basalt serve", "%s", r.message.c_str());
        if (!r.ok()) error_ = r.message;
        return r.ok();
    }
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    bool window_refused() const { return refused_; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    int accept_drafts(int T) {
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    bool resample_row(int row, int64_t, const std::vector<float>& bias, int32_t& tok, std::string& e) {
        const basalt::model::Result r = rt_.session().resample_row(row, bias.data(), tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool, bool, bool, bool& hold) {
        hold = false;
        return true;
    }
    void note_draft_probs(bool) { window_conf_.assign(conf_.begin(), conf_.begin() + n_draft_); }
    void stamp_before_commit() {}
    // each row's pick is the draw of its own index, whatever the width of the window
    bool commit(int keep, std::string&, int phase) {
        if (phase == 2) draws_ += (uint64_t) keep;
        return true;
    }
    void on_token(int32_t) {}
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int, int, bool, bool, bool will_draft, After& after_launch) {
        n_draft_ = 0;
        if (!will_draft || max_window() < 2) return true;
        const int n = drafts_ahead(T, max_window());
        if (basalt::model::Result r = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n); !r.ok()) {
            if (r.status == basalt::model::Status::NotImplemented) return true;
            runtime_.err = r.message;
            return false;
        }
        after_launch();
        const Clock::time_point d0 = Clock::now();
        const auto need = [this](const float* c, int j, int m) { return rt_.policy->may_verify(c, j, m); };
        if (basalt::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        draft_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int, int, bool, Clock::time_point, Clock::time_point, Clock::time_point, Clock::time_point) {}
    void observe_policy(bool, int T, int a, int, Clock::time_point round0) {
        if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
        rt_.policy->observe_window(window_conf_.data(), T, a, ms);
        const size_t t = (size_t) std::clamp(T, 1, kMaxDrafts + 1);
        ++rounds_[t];
        accepted_[t] += a;
        round_ms_[t] += ms;
    }
    void mark_after_window() {}
    void mark_loop_end() {}
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    // the windows by size: rounds, drafts accepted, the measured round and the policy's cost; the drafter's wait
    void decode_end() {
        // the expert source per token drawn: the pack's MB and blobs, the doorbell's read-wait and pool (the drive gauge:
        // read-wait ms per MB read)
        const Experts::Clock c = rt_.model().experts()->clock();
        const double toks = std::max<double>(1.0, (double) (p - tokens0_));
        const double mb = c.file_mb - clock0_.file_mb, rw = c.read_ms - clock0_.read_ms;
        basalt::log::info("basalt serve", "decode experts per token: %.1f MB (%.1f blobs) from the pack, %.1f from the RAM "
                          "tier; read-wait %.1f ms, pool %.1f ms; %.3f ms read-wait per MB", mb / toks,
                          (double) (c.file_blobs - clock0_.file_blobs) / toks, (double) (c.ram_blobs - clock0_.ram_blobs) / toks,
                          rw / toks, (c.pool_ms - clock0_.pool_ms) / toks, mb > 0 ? rw / mb : 0.0);
        // the pool's time split: the process's page faults and CPU time per token against the pool's wall time on its
        // workers (CPU time well below it: the workers wait on the drive's reads behind their faults)
        const platform::ProcessUse use = platform::process_use();
        const double user = (use.user_ms - use0_.user_ms) / toks, sys = (use.system_ms - use0_.system_ms) / toks;
        const double hard = (double) (use.hard_faults - use0_.hard_faults) / toks;
        const double pool = (c.pool_ms - clock0_.pool_ms) / toks;
        const int workers = rt_.model().experts()->pool() ? rt_.model().experts()->pool()->workers() : 1;
        basalt::log::info("basalt serve", "decode per token: %.1f major faults (at least %.1f MB), %.0f minor; CPU %.1f ms user + "
                          "%.1f ms system on all threads, %.0f%% of the pool's %d workers' wall time",
                          hard, hard * 4096 / 1e6, (double) (use.soft_faults - use0_.soft_faults) / toks, user, sys,
                          pool > 0 ? 100.0 * (user + sys) / (pool * workers) : 0.0, workers);
        {   // the pool's layer visits with a major fault against those without: the drive's latency on the critical path
            const int64_t fv = c.fault_visits - clock0_.fault_visits, v = c.visits - clock0_.visits, cv = v - fv;
            const double fms = c.fault_ms - clock0_.fault_ms, cms = c.clean_ms - clock0_.clean_ms;
            const int64_t fp = c.fault_pairs - clock0_.fault_pairs, cp = c.clean_pairs - clock0_.clean_pairs;
            basalt::log::info("basalt serve", "pool visits: %lld with a major fault (%.2f faults each) %.0f us, %.1f us a pair; "
                              "%lld without %.0f us, %.1f us a pair; %.1f of the pool's %.1f ms a token in the faulting ones",
                              (long long) fv, fv ? (double) (c.faults - clock0_.faults) / (double) fv : 0.0,
                              fv ? 1000.0 * fms / (double) fv : 0.0, fp ? 1000.0 * fms / (double) fp : 0.0, (long long) cv,
                              cv ? 1000.0 * cms / (double) cv : 0.0, cp ? 1000.0 * cms / (double) cp : 0.0, fms / toks,
                              (fms + cms) / toks);
        }
        if (max_window() < 2) return;
        std::string line;
        for (int t = 1; t <= kMaxDrafts + 1; ++t) {
            if (rounds_[(size_t) t] == 0) continue;
            char b[160];
            std::snprintf(b, sizeof b, "%sT%d %lld rounds %.0f%% drafts kept %.1f ms (policy %.1f)", line.empty() ? "" : ", ",
                          t, rounds_[(size_t) t],
                          t > 1 ? 100.0 * (double) accepted_[(size_t) t] / ((double) rounds_[(size_t) t] * (t - 1)) : 0.0,
                          round_ms_[(size_t) t] / (double) rounds_[(size_t) t], rt_.policy->cost_ms(t));
            line += b;
        }
        long long rounds = 0;
        for (long long r : rounds_) rounds += r;
        basalt::log::info("basalt serve", "MTP windows: %s; drafting %.1f ms a round, %lld steps run, %lld left out",
                          line.c_str(), rounds > 0 ? draft_ms_ / (double) rounds : 0.0,
                          rt_.session().draft_steps() - steps0_, rt_.session().draft_steps_skipped() - skipped0_);
    }

private:
    Flow prepare_image() override {
        if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed)
            return flow;
        if (!geni) {
            rt_.clear_pictures();
            return Flow::proceed;
        }
        std::string e;
        if (!rt_.place_pictures(emb_path, ids.data(), (int64_t) n, e)) {
            std::printf("ERR %s\n", e.c_str());
            std::fflush(stdout);
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow decode() override { return decode_loop(*this); }
    bool release_room() override { return true; }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        const basalt::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const basalt::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    Flow restore_image() override {
        // no conversation tier: nothing comes back but the session's own
        incoming.reset();
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        resume = 0;
        from_live = false;
        return Flow::proceed;
    }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool turn_checkpoint_at_last_token() const override { return true; }
    DoneCounts done_counts() override {
        const LookupCounts c = rt_.lookup_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        basalt::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    M5Runtime& rt_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    bool own_drafts_ = false;
    std::vector<int32_t> drafts_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    std::array<long long, kMaxDrafts + 2> rounds_{}, accepted_{};
    std::array<double, kMaxDrafts + 2> round_ms_{};
    double draft_ms_ = 0.0;
    long long steps0_ = 0, skipped0_ = 0;
    Experts::Clock clock0_;
    platform::ProcessUse use0_;
    int64_t tokens0_ = 0;
    LookupCounts counts0_;
    std::string error_;
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    double live_ms_ = -1e9;
    int64_t checked_ = -1;   // the last part's end checked this request
};

Flow M5Runtime::run_request() {
    M5Request request(*this);
    return request.execute();
}

// Positions at..to through the session's prompt windows, then the checkpoint of a turn or root part. A read that goes
// layer by layer reads on to the prompt's end in one pass, each layer's experts copied to the card once: the parts'
// ends after `to` are its stops, whose checkpoints the later calls take from the session's copies.
Flow M5Request::read_to(int64_t to) {
    if (at < to) {
        const int64_t last = n - 1;
        int64_t end = to;
        std::vector<int64_t> stops;
        if (to < last && rt_.session().layer_read(last - at)) {
            for (const int64_t s : {root_at, media_at, turn_at})
                if (s > at && s < last) stops.push_back(s);
            end = last;
        }
        rt_.session().set_read_stops(std::move(stops));
        basalt::model::PrefillRequest pr;
        pr.tokens = ids32.data() + at;
        pr.n_tokens = (int) (end - at);
        pr.pos = at;
        pr.total_tokens = (int) (n - 1 - at);
        pr.rows_after = 0;
        const int64_t base = at;
        pr.progress = [this, base](int k) {
            runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
            progress_line("PP", base + k);
            core::progress_beat();
        };
        pr.stop = [this] { return runtime_.halted(); };
        const basalt::model::Result r = rt_.session().prefill_chunk(pr);
        if (runtime_.halted()) {
            cancelled = true;
            return Flow::quit;
        }
        if (r.status == basalt::model::Status::Refused) {   // no room for this prompt: the engine serves on
            basalt::log::warn("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        at = end;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
    }
    // this part's checkpoint, and those of the parts a single pass read past (the request's loop skips them)
    for (const int64_t c : {root_at, media_at, turn_at, n - 1}) {
        if (c < to || c > at || (c > to && c <= checked_)) continue;
        if (part_checkpoint(c) &&
            !rt_.checkpoint_at(c, c == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
            std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        checked_ = std::max(checked_, c);
        if (c == to && at == to) break;   // a part read to its own end: the later parts read and check themselves
    }
    return Flow::proceed;
}

}  // namespace

int serve(program::CommonOptions& o, Mistral5Model& m, Session& s, const basalt::model::ModelAdapter::PreTokenizer& pre) {
    if (o.batch > 0) {
        basalt::log::error("basalt mistral5", "--batch: mistral5 serves one conversation at a time for now");
        return 2;
    }
    core::ModelFile file;
    std::string err;
    if (!file.open(o.model, err) || !file.load_meta(err)) {
        basalt::log::error("basalt mistral5", "--model: %s", err.c_str());
        return 2;
    }
    M5Runtime runtime(o, file, err, m, s);
    runtime.pre_ = pre;
    return runtime.execute();
}

}  // namespace basalt::models::mistral5
