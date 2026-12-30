// src/next/act/serve.cpp - see serve.hpp.
#include "next/act/serve.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/protocol.hpp"
#include "next/act/checkpoints.hpp"
#include "next/act/drafting.hpp"
#include "next/act/parking.hpp"
#include "next/act/pipe.hpp"
#include "next/act/ram.hpp"
#include "next/act/watchdog.hpp"
#include "next/act/window_log.hpp"
#include "next/calc/options.hpp"
#include "next/calc/parking.hpp"
#include "next/calc/picture.hpp"
#include "next/calc/prompt.hpp"
#include "next/calc/reply.hpp"
#include "next/calc/report.hpp"
#include "next/calc/request.hpp"
#include "next/data/memory.hpp"
#include "program/serve/console_stats.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <utility>

namespace basalt::next {
namespace {

using Clock = std::chrono::steady_clock;
using program::grammar::Guard;
using program::grammar::Redraw;
using protocol::emit_text;

constexpr const char* kTag = "basalt serve";
constexpr size_t kHeldPrompts = 64;
constexpr std::chrono::milliseconds kIdle{1000};

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void refuse_if(const std::string& why) {
    if (!why.empty()) throw Failure(why, true);
}

/// A request with what its line only names.
struct Job {
    Request ask;
    Text prompt;
    Pictures pictures;
    std::vector<Overlay> overlays;   // into `pictures`
    std::unique_ptr<Guard> grammar;
    bool scored = false;             // the tokens after the prompt are given (ppl, score)
    int64_t want = 0;
};

std::vector<uint8_t> read_file(const std::string& name) {
    std::vector<uint8_t> bytes;
    std::FILE* const f = platform::open_file_utf8(name, "rb");
    if (f == nullptr) throw Failure("cannot open " + name, true);
    uint8_t part[1 << 16];
    for (size_t got; (got = std::fread(part, 1, sizeof part, f)) > 0;) bytes.insert(bytes.end(), part, part + got);
    std::fclose(f);
    return bytes;
}

void write_file(const std::string& name, const std::vector<uint8_t>& bytes) {
    std::FILE* const f = platform::open_file_utf8(name, "wb");
    const bool written = f != nullptr && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (f == nullptr || std::fclose(f) != 0 || !written) throw Failure("cannot write " + name, true);
}

/// The checkpoints --checkpoint-pool-mib has room for.
int64_t checkpoints_kept(const Options& o, size_t bytes) {
    const size_t most = program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes, o.prompt_cache, 0);
    if (most == 0 && o.prompt_cache > 0)
        throw Failure("--checkpoint-pool-mib " + std::to_string(o.checkpoint_pool_mib) + " fits fewer than two checkpoints of this model (" +
                      std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB each): raise it, or turn checkpoints off with --prompt-cache 0");
    return (int64_t) most;
}

/// A reply under way.
struct Writing {
    Reply reply;
    Drawing how;
    Relaxed rule;
    bool calling = false;          // inside a tool call
    Drafts drafts;                 // for the next window
    Clock::time_point launched;    // the last window
    std::vector<WidthTally> widths;
};

class Server {
public:
    Server(Engine& engine, const Options& o, const TokenIds& ids, Texts& texts)
        : engine_(engine), f_(engine.facts()), o_(o), ids_(ids), texts_(texts), checkpoints_(f_.state_bytes, checkpoints_kept(o, f_.state_bytes)),
          parking_(engine, parking_rules(o, platform::ram_reserve()), o.model), drafting_(f_.drafts, f_.max_window, (int) o.suffix_draft, f_.context), log_(o),
          pipe_(texts, kHeldPrompts), ram_(platform::ram_reserve(), [this] { parking_.shed(); }) {}

    /// Answers the next command; false when there is none, or it was QUIT.
    bool answer();
    /// The conversations outlive the process where the options say so.
    void close() { parking_.close(live_.get(), checkpoints_); }

private:
    bool command(const Command& c);
    void encode(const std::vector<std::string>& words);
    void encode_video(const std::string& line);
    void request(const Command& c);

    Job read_job(const Command& c);
    void read_prompt_ids(const Command& c, Job& j);
    void begin_grammar(Job& j);
    void place(Job& j);
    void begin_score(Job& j);
    void respell(Job& j);

    void leave_free(const std::vector<std::string>& words);
    void sleep(bool now);
    void tell_memory(int64_t reserve);
    void save_now_and_then();
    void write_out();
    bool next(Command& c);
    int64_t go_back(const Text& prompt, const Resume& held);
    int64_t read(const Job& j, int64_t from, Clock::time_point t0);
    Text write(Job& j, Report& r);
    Writing begin_reply(const Job& j);
    Window run(Writing& s, Drawn& drawn);
    void step(Job& j, Writing& s);
    int hold_to_grammar(Job& j, const Reply& r, const Window& w, std::vector<int32_t>& picks, int last, bool& dead);
    Relaxed relaxed_rule(const Job& j) const;
    Text score(const Job& j, Report& r);

    bool halted() { return pipe_.stopped() || ram_.critical(); }
    void tell_console(bool now);
    void tell_work(const char* on);
    program::serve::LookupCounts lookups() const {
        const ExpertUse u = engine_.expert_use();
        return {u.card, u.all, u.offloaded, u.file_blobs};
    }

    Engine& engine_;
    const EngineFacts& f_;
    const Options& o_;
    const TokenIds& ids_;
    Texts& texts_;
    Checkpoints checkpoints_;
    std::unique_ptr<Text> live_;   // what the engine's caches hold up to its position; none while a request changes it
    Parking parking_;
    Drafting drafting_;
    WindowLog log_;
    program::serve::ConsoleStats console_;
    Pipe pipe_;
    RamGuard ram_;
    bool asleep_ = false;
    Clock::time_point saved_ = Clock::now();   // what the engine learned of its experts
};

// ---- commands

void Server::write_out() {
    const Busy busy("parking");
    parking_.write_out(live_.get(), checkpoints_);
}

/// Waits for the next command. What the end of the process would lose goes to disk once none has come for a while: a client's
/// next turn usually comes sooner.
bool Server::next(Command& c) {
    if (!asleep_ && live_ && parking_.on_disk() && pipe_.quiet(kIdle)) write_out();
    return pipe_.next(c);
}

bool Server::answer() {
    Command c;
    if (!next(c)) return log::info(kTag, "input pipe closed"), false;
    try {
        return command(c);
    } catch (const Failure& e) {
        emit_text(std::string(c.line.starts_with("ENC") ? "ENC ERR " : "ERR ") + e.what() + "\n");
        if (!e.refused) throw;
        log::warn(kTag, "refused: %s", e.what());
    }
    return true;
}

/// VRAM [MIB]: the experts' slots leave so much of the card free, without a number what the start did.
void Server::leave_free(const std::vector<std::string>& words) {
    const int64_t mib = read_reserve(words, o_.vram_reserve_mib);
    if (mib < 0) throw Failure("expected: VRAM [reserve_mib]", true);
    const Busy busy("vram");
    sleep(false);
    engine_.leave_free((uint64_t) mib * kMiB);
    tell_memory(mib);
}

/// Before the server has the driver suspend this process, and after it is back.
void Server::sleep(bool now) {
    if (now == asleep_) return;
    if (now && live_ && parking_.on_disk()) write_out();
    const Busy busy(now ? "sleep" : "wake");
    if (now) engine_.sleep();
    else engine_.wake();
    asleep_ = now;
    platform::ram_guard_pause(now);   // asleep, the driver keeps the card's memory in RAM
}

void Server::tell_memory(int64_t reserve) {
    emit_text(memory_line(engine_.expert_memory(), reserve, Device::free_bytes()));
    tell_console(true);
}

void Server::save_now_and_then() {
    if (o_.expert_profile_save_every <= 0 || ms_since(saved_) < 60e3 * (double) o_.expert_profile_save_every) return;
    engine_.save_learned("between requests");
    saved_ = Clock::now();
}

bool Server::command(const Command& c) {
    refuse_if(c.error);
    const std::vector<std::string> words = words_of(c.line);
    const std::string name = words.empty() ? "" : words[0];
    const uint64_t handle = words.size() > 1 ? std::strtoull(words[1].c_str(), nullptr, 10) : 0;
    if (name == "QUIT") return engine_.save_learned("QUIT"), false;
    save_now_and_then();
    if (name == "VRAM") return leave_free(words), true;
    if (name == "SLEEP" || name == "WAKE") return sleep(name == "SLEEP"), tell_memory(o_.vram_reserve_mib), true;
    if (name == "STATS") return console_.on = true, tell_console(true), true;
    if (name == "PFREE") return pipe_.release(handle), true;
    if (asleep_) sleep(false);   // the server woke the process for a request
    if (name == "ENC") return encode(words), true;
    if (name == "ENCV") return encode_video(c.line), true;
    if (name == "BSTOP" || name == "BYIELD") return true;   // for a slot whose request has ended
    if (name == "PMATCH") {   // what each idle slot holds of the prompt
        std::vector<int32_t> ids;
        if (!pipe_.held(handle, ids)) throw Failure("the held prompt is gone", true);
        return emit_text("PMATCH " + std::to_string(handle) + "\n"), true;
    }
    for (const char* other : {"PROBE", "VRAM", "SLEEP", "WAKE", "SGEN", "SGENI", "BGEN", "BGENI"})
        if (name == other) throw Failure(name + ": this model does not take it", true);
    engine_.rest();
    return request(c), true;
}

void Server::encode(const std::vector<std::string>& words) {
    if (!o_.vision) throw Failure("this engine was started without --vision", true);
    if (words.size() < 3 || words.size() % 2 == 0) throw Failure("expected: ENC <image> <output> [<image> <output> ...]", true);
    const Busy busy("pictures");
    std::vector<ImageFile> files;
    for (size_t i = 1; i < words.size(); i += 2) files.push_back({words[i], read_file(words[i])});
    const std::vector<Picture> pictures = engine_.encode(files);
    std::string lines;
    for (size_t i = 0; i < pictures.size(); ++i) {
        const Picture& p = pictures[i];
        write_file(words[2 * i + 2], picture_record(p, f_.width));
        lines += encoded_line(p.nx * p.ny, p, p.ms) + "\n";
    }
    emit_text(lines);
}

void Server::encode_video(const std::string& line) {
    if (!o_.vision) throw Failure("this engine was started without --vision", true);
    vision::VideoOptions ask;
    std::string from, to, err;
    if (!vision::parse_encv(line, from, to, ask, err)) throw Failure(err, true);
    const Busy busy("a video");
    const Film film = engine_.encode_video(from, ask);
    std::vector<uint8_t> records;
    double ms = 0;
    for (const Picture& p : film.groups) {
        const std::vector<uint8_t> one = picture_record(p, f_.width);
        records.insert(records.end(), one.begin(), one.end());
        ms += p.ms;
    }
    write_file(to, records);
    emit_text(encoded_line((int) film.groups.size(), film.groups.front(), ms) + " " + vision::times_text(film.times) + "\n");
}

void Server::tell_console(bool now) {
    if (console_.due(Clock::now(), now)) emit_text(console_.slot_lines());
}

void Server::tell_work(const char* on) {
    if (const std::string line = engine_.work_line(); !line.empty()) log::info(kTag, "%s: %s", on, line.c_str());
}

// ---- a request's line

void Server::read_prompt_ids(const Command& c, Job& j) {
    std::vector<int32_t>& ids = j.prompt.ids;
    std::string more = j.ask.prompt, err;
    if (c.text) {
        ids = c.ids;
        return;
    }
    const bool named = more[0] == '#';   // a held prompt, and with + the reply so far
    if (named) {
        char* end = nullptr;
        if (!pipe_.held(std::strtoull(more.c_str() + 1, &end, 10), ids)) throw Failure("bad request: the held prompt is gone", true);
        more = *end == '+' ? end + 1 : "";
        if (!more.empty()) j.ask.reply = (int64_t) ids.size();
    }
    if (named && more.empty()) return;
    const std::vector<int32_t> rest = read_ids(more, err);
    refuse_if(err.empty() ? "" : "bad request: " + err);
    ids.insert(ids.end(), rest.begin(), rest.end());
}

void Server::begin_grammar(Job& j) {
    if (j.ask.grammar.empty()) return;
    if (!texts_.grammar) return log::warn(kTag, "the request has a grammar but this engine runs with --grammar off; ignored");
    const std::vector<int64_t> ids(j.prompt.ids.begin(), j.prompt.ids.end());
    const size_t given = j.ask.made > 0 ? std::min(ids.size(), (size_t) j.ask.made) : ids.size();
    std::string err;
    j.grammar = std::make_unique<Guard>(*texts_.grammar);
    if (!j.grammar->begin(j.ask.grammar, ids.data(), given, err)) throw Failure("grammar: " + err, true);
    if (!j.grammar->on()) return j.grammar.reset();
    if (j.grammar->scan(j.prompt.ids.data() + given, (int) (ids.size() - given), 0) >= 0)
        throw Failure("grammar: the tokens already generated do not satisfy the grammar", true);
}

void Server::place(Job& j) {
    if (j.ask.pictures.empty()) return;
    if (!o_.vision && !o_.vision_external) throw Failure("this engine was started without --vision or --vision-external", true);
    j.pictures = read_records(read_file(j.ask.pictures), f_.width);
    refuse_if(j.pictures.error);
    std::vector<int64_t> pads = {ids_.image_pad};
    if (ids_.video_pad >= 0) pads.push_back(ids_.video_pad);
    Placed placed = place_pictures(j.prompt.ids, pads, j.pictures);
    refuse_if(placed.error);
    j.prompt.images = std::move(placed.images), j.overlays = std::move(placed.overlays);
}

void Server::begin_score(Job& j) {
    if (j.ask.chunk < 0 && j.ask.score < 0) return;
    if (!j.ask.pictures.empty()) throw Failure("ppl: text only", true);
    program::PplGate& gate = program::PplGate::get();
    const std::vector<int64_t> ids(j.prompt.ids.begin(), j.prompt.ids.end());
    const int64_t n = (int64_t) ids.size();
    std::string err;
    const bool ok = j.ask.score >= 0 ? gate.begin_stream(ids.data(), n, j.ask.score, j.ask.score_top, f_.vocab, err)
                                     : gate.begin(j.ask.chunk, ids.data(), n, f_.vocab, err);
    if (!ok) throw Failure(err, true);
    if (j.ask.score >= 0) j.prompt.ids.resize((size_t) j.ask.score + 1), j.ask.max_new = gate.end() - gate.first();
    j.scored = true;
}

Job Server::read_job(const Command& c) {
    Job j;
    j.ask = read_request(c.line, f_.vocab, o_.more_samplers == "on");
    refuse_if(j.ask.error);
    read_prompt_ids(c, j);
    begin_grammar(j);
    begin_score(j);
    place(j);
    j.prompt.steered = f_.steering.empty() || j.ask.steering != 0;
    std::string refusal;
    const int64_t n = (int64_t) j.prompt.ids.size();
    j.want = room_to_write(n, j.ask.max_new, c.text && j.ask.clip != 0, f_.context, refusal);
    refuse_if(refusal);
    if (c.text) emit_text("PT " + std::to_string(n) + " " + std::to_string(j.want) + "\n");
    for (const int32_t id : j.prompt.ids)
        if (id < 0 || id >= f_.vocab) throw Failure("a token id is outside the vocabulary", true);
    if (!j.scored) respell(j);
    return j;
}

void Server::respell(Job& j) {
    if (!live_) return;
    Respelled r = respelled(*live_, j.prompt, j.want, f_.context, [&](int32_t id) { return texts_.spelled(id); });
    if (r.ids.empty()) return;
    log::info(kTag, "the prompt keeps the reply's own tokens up to %lld: the same bytes in other pieces (%+lld tokens)",
              (long long) r.until, (long long) r.longer);
    j.prompt.ids = std::move(r.ids);
    if (j.ask.reply >= r.until) j.ask.reply += r.longer;
}

// ---- a request

void Server::request(const Command& c) {
    pipe_.forget_stop();   // one that came between requests is for none
    ram_.forget();
    const Busy busy("request");
    Job job = read_job(c);
    const Clock::time_point t0 = Clock::now();
    Report r;
    r.prompt = (int64_t) job.prompt.ids.size();
    if (console_.on) console_.start(0), tell_console(true);
    const Resume held = resume_point(live_.get(), checkpoints_.held(), job.prompt);
    const bool goes_on = held.checkpoint < 0 && held.at > 0 && held.at >= parking_.find(job.prompt).tokens;
    if (ram_.wait(platform::ram_continues_live(goes_on, r.prompt - held.at), [&] { return pipe_.stopped(); })) {
        r.reused = go_back(job.prompt, held);
        emit_text("RESUME " + std::to_string(r.reused) + "\n");
        core::progress_at("reading the prompt, from token", r.reused);
        r.read = read(job, r.reused, t0);
        r.prompt_ms = ms_since(t0);
        emit_text("REUSED " + std::to_string(r.reused) + "\n");
    }
    if (halted()) {
        r.finish = "cancel";
    } else {
        tell_work("prompt");
        const ExpertUse before = engine_.expert_use();
        const Clock::time_point from = Clock::now();
        Text held = job.scored ? score(job, r) : write(job, r);
        r.decode_ms = ms_since(from);
        r.experts = used_since(engine_.expert_use(), before);
        if (o_.prompt_cache > 0) live_ = std::make_unique<Text>(std::move(held));
        tell_work("decode");
    }
    r.checkpoints = checkpoints_.size();
    tell_console(true);
    log::info(kTag, "%s", request_text(r).c_str());
    if (const std::string line = expert_text(r.experts); !line.empty()) log::info(kTag, "%s", line.c_str());
    if (ram_.was_critical()) throw Failure(ram_.why(), true);   // the client gets the reason; the engine serves on
    emit_text(done_line(r));
}

/// Brings the engine to the longest start of `prompt` there is: `held` of the live conversation, or a parked one, which it
/// then changes places with. The tokens of it.
int64_t Server::go_back(const Text& prompt, const Resume& held) {
    const Parking::Found parked = parking_.find(prompt);
    const std::unique_ptr<core::SavedConversation> comes = parked.tokens > held.at ? parking_.take(prompt, parked) : nullptr;
    const bool goes_on = !comes && held.checkpoint < 0 && held.at > 0;
    if (live_ && !goes_on) parking_.park(*live_, checkpoints_, comes ? 0 : held.at, comes ? comes->bytes() : 0);
    live_.reset();
    Resume to = held;
    if (comes) {
        Text text;
        const bool back = parking_.put_back(*comes, text, checkpoints_) > 0;
        if (!back) checkpoints_.clear();
        to = resume_point(back ? &text : nullptr, checkpoints_.held(), prompt);
    }
    const uint8_t* const state = to.checkpoint >= 0 ? checkpoints_.use(to.checkpoint) : nullptr;
    checkpoints_.keep_below(prompt, to.at);   // the prompt's rows go over what the others point to
    if (state != nullptr) engine_.load_state(to.at, state);
    engine_.steer(prompt.steered);
    return to.at;
}

/// Reads the prompt but for its last token, which starts the first window, and keeps a checkpoint at each of its stops. The
/// rows read until the client's stop.
int64_t Server::read(const Job& j, int64_t from, Clock::time_point t0) {
    const int64_t n = (int64_t) j.prompt.ids.size(), last = n - 1, rows = std::max<int64_t>(0, last - from);
    int64_t reached = from;
    const auto progress = [&](int64_t done) {
        reached = from + done;
        emit_text(progress_line(reached, from, n, ms_since(t0)));
        core::progress_beat();
    };
    Stops stops;
    if (o_.prompt_cache > 0) {
        for (const int64_t s : stop_positions(turn_stops(j.prompt, from, j.ask.reply, ids_, o_.prompt_cache_root)))
            if (s > from && s <= last) stops.at.push_back(s);
        stops.at = spaced_stops(stops.at, from, last, f_.keep_every, o_.prompt_cache - 1);
        for (size_t i = 0; i < stops.at.size(); ++i) stops.to.push_back(checkpoints_.take());
    }
    const auto keep_reached = [&](int64_t upto) {
        for (size_t i = 0; i < stops.at.size(); ++i) {
            if (stops.at[i] > upto) {
                checkpoints_.give_back(stops.to[i]);
                continue;
            }
            Text held{{j.prompt.ids.begin(), j.prompt.ids.begin() + stops.at[i]}, {}, j.prompt.steered};
            for (const Image& image : j.prompt.images)
                if (image.start < stops.at[i]) held.images.push_back(image);
            checkpoints_.keep(std::move(held), stops.to[i]);
        }
    };
    try {
        engine_.read(j.prompt.ids.data() + from, rows, from, rows, j.overlays, stops, {progress, [&] { return halted(); }});
    } catch (const Failure&) {
        const bool wanted = halted();
        keep_reached(wanted ? reached : 0);
        if (!wanted) throw;
        return std::clamp<int64_t>(reached - from, 0, n - from);
    }
    if (rows > 0) progress(rows);
    keep_reached(last);
    return n - from;
}

// ---- its reply

/// The picks up to `last` held to the grammar: the first one it refuses is drawn again, and nothing after it stands. The
/// last row that does; `dead` when the grammar allows no token there.
int Server::hold_to_grammar(Job& j, const Reply& r, const Window& w, std::vector<int32_t>& picks, int last, bool& dead) {
    if (!j.grammar || !j.grammar->on()) return last;
    const Sent s = picks_to_send(r, w, picks.data(), last, ids_.eos);
    const int refused = j.grammar->scan(picks.data(), s.first + s.count, s.first);
    if (refused < 0) return last;
    const auto draw = [&](const std::vector<float>& bias, int32_t& token) { return token = engine_.draw_again(refused, bias.data()), true; };
    const auto logits = [&](std::vector<float>& to) { return to = engine_.logits(refused), true; };
    const Redraw verdict = j.grammar->redraw(j.ask.bias, draw, logits, picks[(size_t) refused]);
    if (verdict == Redraw::failed) throw Failure("the masked draw failed");
    dead = verdict == Redraw::dead;
    return dead ? refused - 1 : refused;
}

/// Which drafts of the reply stay though they were not drawn: none of a greedy one, a biased one or one held to a grammar.
Relaxed Server::relaxed_rule(const Job& j) const {
    const bool exact = j.ask.how.greedy || !j.ask.bias.empty() || j.grammar;
    return {exact ? 0 : j.ask.relaxed >= 0 ? j.ask.relaxed : o_.relaxed_drafting, ids_.control, ids_.call_open, ids_.call_close};
}

Writing Server::begin_reply(const Job& j) {
    Writing w;
    Reply& r = w.reply;
    r.held.reserve(j.prompt.ids.size() + (size_t) j.want + (size_t) f_.max_window);
    r.held.assign(j.prompt.ids.begin(), j.prompt.ids.end() - 1);
    r.token = j.prompt.ids.back(), r.most = j.want;
    engine_.fit((int64_t) r.held.size(), true);
    engine_.set_bias(j.ask.bias.empty() ? nullptr : j.ask.bias.data());
    w.how = {j.ask.how, nullptr};
    if (!j.ask.seeded) w.how.how.seed = (uint64_t) Clock::now().time_since_epoch().count();
    w.widths.resize((size_t) f_.max_window + 1);
    w.rule = relaxed_rule(j);
    w.calling = in_call(j.prompt.ids.data(), j.prompt.ids.size(), false, w.rule);
    drafting_.begin(j.prompt.ids);
    log_.begin(j.ask.how.temperature, f_.max_window);
    return w;
}

/// The reply's next window, with its drafts and its draws.
Window Server::run(Writing& s, Drawn& drawn) {
    const int64_t at = (int64_t) s.reply.held.size();
    const Window w = next_window(s.reply, {}, drafting_.choose(s.drafts), (int) std::min<int64_t>(f_.max_window, f_.context - at));
    const std::vector<int32_t> history = penalty_history(s.reply, w, s.how.how.penalty_last_n);
    Drawing d = s.how;
    d.how.counter = s.reply.draws, d.history = history.empty() ? nullptr : history.data();
    d.drafts = s.rule.least > 0 && w.drafts() > 0 ? w.tokens.data() + 1 : nullptr;
    if (console_.on) console_.lookups_begin(lookups());
    s.launched = Clock::now();
    drawn = engine_.window(w.tokens.data(), w.rows(), at, d);
    return w;
}

/// One window: its tokens go out, and the drafts for the next one are made meanwhile.
void Server::step(Job& j, Writing& s) {
    const Clock::time_point t0 = Clock::now();
    const int64_t at = (int64_t) s.reply.held.size();
    Drawn drawn;
    const Window w = run(s, drawn);
    const double run_ms = ms_since(s.launched);
    std::vector<int32_t> picks(drawn.picks, drawn.picks + w.rows());
    bool dead = false;
    const int standing = drawn.chances != nullptr ? last_standing(w, picks, drawn.chances, s.rule, s.calling, s.reply.relaxed) : last_standing(w, picks.data());
    const int last = hold_to_grammar(j, s.reply, w, picks, standing, dead);
    log_.rows(engine_, at, last + 1);
    Sent sent;
    std::tie(s.reply, sent) = after_window(std::move(s.reply), w, picks.data(), last, dead, ids_.eos);
    const Reply& r = s.reply;
    s.calling = in_call(picks.data() + sent.first, (size_t) sent.count, s.calling, s.rule);
    std::vector<float> chances;
    if (j.ask.logprobs >= 0 && sent.count > 0)
        chances = engine_.logprobs(sent.first, {picks.begin() + sent.first, picks.begin() + sent.first + sent.count}, j.ask.logprobs);
    // the drafter starts first: the card works while the tokens go out
    const int kept = std::max(0, last - w.forced);
    drafting_.verified(kept, picks.data() + sent.first, sent.count);
    const bool drafts_next = r.finish == nullptr && f_.drafts.most > 0;
    if (drafts_next) engine_.draft_begin(r.token, (int64_t) r.held.size(), drafting_.ahead(w.rows()));
    emit_text(token_lines(picks.data(), sent, chances.empty() ? nullptr : chances.data(), j.ask.logprobs));
    core::progress_beat();
    const auto worth = [&](const float* chance, int made, int most) { return drafting_.worth(chance, made, most); };
    s.drafts = drafts_next ? engine_.draft_end(worth) : Drafts{};
    const double ms = ms_since(t0), before = std::chrono::duration<double, std::milli>(s.launched - t0).count();
    log_.window({w.rows(), kept, drafting_.repeated(), before, run_ms, ms - before - run_ms});
    if (r.windows > 1 && r.finish == nullptr) {   // the first window, and one that ends the reply, take another time
        drafting_.took(ms);
        WidthTally& t = s.widths[(size_t) w.rows()];
        ++t.windows, t.kept += kept, t.ms += ms;
    }
    if (console_.on) console_.window(0, w.drafts(), kept, sent.count), console_.lookups_end(lookups()), tell_console(false);
}

/// Writes the reply; what the engine's caches hold after it.
Text Server::write(Job& j, Report& out) {
    Writing w = begin_reply(j);
    Reply& r = w.reply;
    while (r.finish == nullptr) {
        step(j, w);
        ram_.shed();
        if (r.finish == nullptr && halted()) r.finish = "cancel";
    }
    out.made = r.sent, out.windows = r.windows, out.offered = r.offered, out.accepted = r.accepted, out.relaxed = r.relaxed, out.finish = r.finish;
    if (const std::string line = width_text(w.widths); !line.empty()) log::info(kTag, "%s", line.c_str());
    return {std::move(r.held), j.prompt.images, j.prompt.steered};
}

/// Scores the tokens after the prompt, given ones, in place of a reply.
Text Server::score(const Job& j, Report& out) {
    program::PplGate& gate = program::PplGate::get();
    Drawing d;
    d.how.greedy = true, d.how.temperature = 0;
    engine_.set_bias(nullptr);
    std::string err;
    std::vector<int32_t> held(j.prompt.ids.begin(), j.prompt.ids.end() - 1);
    const int most = std::min(j.ask.forced_rows, f_.max_window);
    out.finish = "length";
    while (out.made < j.want && (int64_t) held.size() < gate.end()) {
        const int64_t at = (int64_t) held.size();
        std::vector<int32_t> tokens;
        std::string lines;
        for (int64_t p = at; p < std::min<int64_t>(at + most, gate.end()); ++p) tokens.push_back(gate.token(p));
        engine_.window(tokens.data(), (int) tokens.size(), at, d);
        for (size_t t = 0; t < tokens.size(); ++t, ++out.made) {
            if (!gate.score(at + (int64_t) t, engine_.logits((int) t), err)) throw Failure("ppl: " + err);
            lines += "T " + std::to_string(gate.token(at + (int64_t) t + 1)) + "\n";
        }
        held.insert(held.end(), tokens.begin(), tokens.end());
        ++out.windows;
        emit_text(lines);
        core::progress_beat();
        if (halted()) return out.finish = "cancel", Text{std::move(held), {}, j.prompt.steered};
    }
    if (!gate.finish(err)) throw Failure(err);
    return {std::move(held), {}, j.prompt.steered};
}

/// What is left on the card once everything has its memory.
void report_free_memory() {
    const uint64_t free = Device::free_bytes() >> 20;
    if (free >= Device::least_free() >> 20) log::info(kTag, "%llu MiB of VRAM free with everything loaded", (unsigned long long) free);
    else log::warn(kTag, "only %llu MiB of VRAM free, requests may stall; close other programs that use the GPU", (unsigned long long) free);
}

}  // namespace

int serve(Engine& engine, const Options& o, const TokenIds& ids, Texts& texts, const std::string& commit) {
    program::PplGate::configure(o.ppl_base, o.ppl_out);
    Server server(engine, o, ids, texts);
    report_free_memory();
    start_watchdog();
    emit_text(start_lines(engine.facts(), engine.expert_memory(), Device::free_bytes(), o, ids.eos, texts.no_text.empty(), BASALT_VERSION, commit, platform::cpu_l3_groups()) + "READY " +
              std::to_string(engine.facts().context) + " stop\n");
    while (server.answer()) {}
    server.close();
    return 0;
}

}  // namespace basalt::next
