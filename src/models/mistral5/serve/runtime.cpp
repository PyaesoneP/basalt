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
#include "models/mistral5/experts.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5 {
namespace {

using namespace basalt::program::serve;
using Clock = std::chrono::steady_clock;

class M5Runtime final : public Runtime {
public:
    M5Runtime(program::CommonOptions& options, core::ModelFile& file, std::string& error, Mistral5Model& m, Session& s)
        : Runtime(options, file, error, vocab_n_, vocab_), m_(m), s_(s), vocab_n_(m.geo().n_vocab) {}

    int init_before_input() override {
        policy.emplace(s_.max_window());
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
    void enc_command(const std::string&) override {
        std::printf("ENC ERR mistral5's image encoder is not ported yet\n");
        std::fflush(stdout);
    }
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
    /// The windows' policy (basalt/spec/draft_policy.hpp): learns this machine's round times and the drafter's acceptance.
    std::optional<basalt::spec::DraftPolicy> policy;

private:
    Mistral5Model& m_;
    Session& s_;
    int64_t vocab_n_ = 0;
    std::optional<program::grammar::PackVocab> vocab_;
};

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
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    void decode_state_begin() {
        draws_ = 0;
        n_draft_ = 0;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
    }
    void decode_stats_begin() { counts0_ = rt_.lookup_counts(); }
    int max_window() const { return rt_.session().max_window(); }
    int max_verify_window() const { return std::max(1, max_window()); }
    int draft_window() {
        const int T = rt_.policy->window(conf_.data(), n_draft_);
        return (int) std::max<int64_t>(1, std::min<int64_t>(T, runtime_.o.max_context - p));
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
        const auto need = [this](const float* c, int j, int m) { return rt_.policy->may_verify(c, j, m); };
        if (basalt::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int, int, bool, Clock::time_point, Clock::time_point, Clock::time_point, Clock::time_point) {}
    void observe_policy(bool, int T, int a, int, Clock::time_point round0) {
        if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
        rt_.policy->observe_window(window_conf_.data(), T, a,
                                   std::chrono::duration<double, std::milli>(Clock::now() - round0).count());
    }
    void mark_after_window() {}
    void mark_loop_end() {}
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {}

private:
    Flow prepare_image() override {
        if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed)
            return flow;
        if (geni) {
            std::printf("ERR mistral5's image input is not ported yet\n");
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
    LookupCounts counts0_;
    std::string error_;
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    double live_ms_ = -1e9;
};

Flow M5Runtime::run_request() {
    M5Request request(*this);
    return request.execute();
}

// Positions at..to through the session's prompt windows, then the checkpoint of a turn or root part.
Flow M5Request::read_to(int64_t to) {
    if (at < to) {
        basalt::model::PrefillRequest pr;
        pr.tokens = ids32.data() + at;
        pr.n_tokens = (int) (to - at);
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
        at = to;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
    }
    if (part_checkpoint(to) &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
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
