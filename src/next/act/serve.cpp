// src/next/act/serve.cpp - see serve.hpp.
#include "next/act/serve.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/program/ppl_gate.hpp"
#include "basalt/protocol.hpp"
#include "next/act/checkpoints.hpp"
#include "next/act/files.hpp"
#include "next/act/jobs.hpp"
#include "next/act/parking.hpp"
#include "next/act/pipe.hpp"
#include "next/act/ram.hpp"
#include "next/act/watchdog.hpp"
#include "next/act/writer.hpp"
#include "next/calc/options.hpp"
#include "next/calc/parking.hpp"
#include "next/calc/picture.hpp"
#include "next/calc/prompt.hpp"
#include "next/calc/reply.hpp"
#include "next/calc/report.hpp"
#include "next/calc/request.hpp"
#include "next/calc/turns.hpp"
#include "next/data/memory.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <memory>
#include <utility>

namespace basalt::next {
namespace {

using Clock = std::chrono::steady_clock;
using protocol::emit_text;

constexpr const char* kTag = "basalt serve";
constexpr size_t kHeldPrompts = 64;
constexpr std::chrono::milliseconds kIdle{1000};
constexpr double kOver = 1e12;   // ms: a turn that has had its time

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

void refuse_if(const std::string& why) {
    if (!why.empty()) throw Failure(why, true);
}

/// A request in a batch slot whose reply is under way.
struct Running {
    Job job;
    Writing w;
    Report r;
    Clock::time_point from;                          // its first window
    std::unique_ptr<core::SavedConversation> copy;   // its conversation as it last left the card, with its checkpoints
    bool aside = false;                              // it is there only: another one has the card
    bool stopped = false;
};

/// The checkpoints --checkpoint-pool-mib has room for.
int64_t checkpoints_kept(const Options& o, size_t bytes) {
    const size_t most = program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes, o.prompt_cache, 0);
    if (most == 0 && o.prompt_cache > 0)
        throw Failure("--checkpoint-pool-mib " + std::to_string(o.checkpoint_pool_mib) + " fits fewer than two checkpoints of this model (" +
                      std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB each): raise it, or turn checkpoints off with --prompt-cache 0");
    return (int64_t) most;
}

class Server {
public:
    Server(Engine& engine, const Options& o, const TokenIds& ids, Texts& texts)
        : engine_(engine), f_(engine.facts()), o_(o), ids_(ids), texts_(texts),
          checkpoints_(f_.state_bytes, checkpoints_kept(o, f_.state_bytes),
                       (int64_t) (((uint64_t) o.checkpoint_pool_mib << 20) / std::max<size_t>(f_.state_bytes, 1))),
          parking_(engine, parking_rules(o, platform::ram_reserve()), o.model), writer_(engine, o, ids),
          pipe_(texts, kHeldPrompts), jobs_(f_, o, ids, texts, pipe_), ram_(platform::ram_reserve(), [this] { parking_.shed(); }) {}

    /// Answers the next command; false when there is none, or it was QUIT.
    bool answer();
    /// The conversations outlive the process where the options say so.
    void close() { parking_.close(live_.get(), checkpoints_); }

private:
    bool command(const Command& c);
    void encode(const std::vector<std::string>& words);
    void encode_video(const std::string& line);
    void request(const Command& c);
    bool open(Job& j, Report& r);
    void tell_end(const Job& j, Report& r);

    // batch slots
    void admit(const Command& c);
    void turn();
    void end_slot();
    bool make_way();
    bool set_aside();
    void take_card(Running& r);
    void stop_slot(int slot);

    void leave_free(const std::vector<std::string>& words);
    void sleep(bool now);
    void tell_memory(int64_t reserve);
    void save_now_and_then();
    void write_out();
    bool next(Command& c);
    int64_t go_back(const Text& prompt, const Resume& held);
    int64_t read(const Job& j, Report& r, Clock::time_point t0);
    int64_t fall_back(const Text& prompt);
    Text write(Job& j, Report& r);
    Text close_reply(const Job& j, Writing& w, Report& r) const;
    Text score(const Job& j, Report& r);

    bool halted() { return pipe_.stopped() || ram_.critical(); }
    void tell_work(const char* on);

    Engine& engine_;
    const EngineFacts& f_;
    const Options& o_;
    const TokenIds& ids_;
    Texts& texts_;
    Checkpoints checkpoints_;
    std::unique_ptr<Text> live_;   // what the engine's caches hold up to its position; none while a request changes it
    Parking parking_;
    Writer writer_;
    Pipe pipe_;
    JobReader jobs_;
    RamGuard ram_;
    std::deque<Running> running_;   // the first one is on the card, or the next to be
    double ran_ = 0, change_ = 0;   // ms: its turn so far; what a change takes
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
    if (!asleep_ && live_ && running_.empty() && parking_.on_disk() && pipe_.quiet(kIdle)) write_out();
    return pipe_.next(c);
}

bool Server::answer() {
    Command c;
    // a reply's first window comes before anything else: it takes the drafter past the prompt, whose last row is still on the card
    const bool turns = !running_.empty() && (running_.front().w.reply.windows == 0 || pipe_.quiet(std::chrono::milliseconds(0)));
    if (!turns && !next(c)) return log::info(kTag, "input pipe closed"), false;
    try {
        return turns ? (turn(), true) : command(c);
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
    writer_.tell_console(true);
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
    if (!running_.empty())
        for (const char* other : {"VRAM", "SLEEP", "WAKE"})
            if (name == other) throw Failure(name + ": not while batch slots are decoding", true);
    if (name == "VRAM") return leave_free(words), true;
    if (name == "SLEEP" || name == "WAKE") return sleep(name == "SLEEP"), tell_memory(o_.vram_reserve_mib), true;
    if (name == "STATS") return writer_.console().on = true, writer_.tell_console(true), true;
    if (name == "PFREE") return pipe_.release(handle), true;
    if (asleep_) sleep(false);   // the server woke the process for a request
    if (name == "ENC") return encode(words), true;
    if (name == "ENCV") return encode_video(c.line), true;
    if (name == "BSTOP") return stop_slot(slot_named(c.line)), true;
    if (name == "PMATCH") {
        std::vector<int32_t> ids;
        if (!pipe_.held(handle, ids)) throw Failure("the held prompt is gone", true);
        return emit_text(match_line(handle, (int) o_.batch)), true;
    }
    for (const char* other : {"PROBE", "SGEN", "SGENI"})
        if (name == other) throw Failure(name + ": this engine does not take it", true);
    engine_.rest();
    if (name.starts_with("BGEN")) admit(c);
    else request(c);
    return true;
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

void Server::tell_work(const char* on) {
    if (const std::string line = engine_.work_line(); !line.empty()) log::info(kTag, "%s: %s", on, line.c_str());
}

// ---- a request

void Server::request(const Command& c) {
    const Busy busy("request");
    ram_.forget();
    Job job = jobs_.read(c, live_.get());
    if (!make_way()) throw Failure("no RAM for the conversation of a batch slot while this request runs", true);
    Report r;
    if (open(job, r)) {
        tell_work("prompt");
        const ExpertUse before = engine_.expert_use();
        const Clock::time_point from = Clock::now();
        Text held = job.scored ? score(job, r) : write(job, r);
        r.decode_ms = ms_since(from);
        r.experts = used_since(engine_.expert_use(), before);
        if (o_.prompt_cache > 0) live_ = std::make_unique<Text>(std::move(held));
        tell_work("decode");
    }
    tell_end(job, r);
    emit_text(yield_line(pipe_.yield_wanted(), r) + done_line(r));
}

/// Reads its prompt; false when its reply is not to begin.
bool Server::open(Job& job, Report& r) {
    const Clock::time_point t0 = Clock::now();
    r.prompt = (int64_t) job.prompt.ids.size();
    if (writer_.console().on) writer_.console().start(std::max(job.slot, 0)), writer_.tell_console(true);
    const Resume held = resume_point(live_.get(), checkpoints_.held(), job.prompt);
    const bool goes_on = held.checkpoint < 0 && held.at > 0 && held.at >= parking_.find(job.prompt).tokens;
    if (ram_.wait(platform::ram_continues_live(goes_on, r.prompt - held.at), [&] { return pipe_.stopped(); })) {
        r.reused = go_back(job.prompt, held);
        emit_text("RESUME " + std::to_string(r.reused) + "\n");
        core::progress_at("reading the prompt, from token", r.reused);
        r.read = read(job, r, t0);
        r.prompt_ms = ms_since(t0);
        emit_text("REUSED " + std::to_string(r.reused) + "\n");
    }
    const bool ended = halted() || r.yielded >= 0;
    r.finish = ended ? "cancel" : "length";
    return !ended;
}

/// The log's lines on a request that is over; throws when it had to end for want of RAM: its client gets the reason.
void Server::tell_end(const Job& j, Report& r) {
    r.checkpoints = checkpoints_.size();
    writer_.tell_console(true);
    log::info(kTag, "%s%s", j.slot < 0 ? "" : ("slot " + std::to_string(j.slot) + ": ").c_str(), request_text(r).c_str());
    if (const std::string line = expert_text(r.experts); !line.empty()) log::info(kTag, "%s", line.c_str());
    if (ram_.was_critical()) throw Failure(ram_.why(), true);
}

// ---- requests in batch slots: each has the card for a turn of whole windows, and waits in RAM meanwhile

/// BGEN: its prompt is read now, and its reply written in the turns that follow.
void Server::admit(const Command& c) {
    const Busy busy("request");
    ram_.forget();
    const SlotRequest ask = slot_request(c.line, (int) o_.batch);
    refuse_if(ask.error);
    for (const Running& r : running_)
        if (r.job.slot == ask.slot) throw Failure("BGEN: slot " + std::to_string(ask.slot) + " has a request", true);
    Command own = c;
    own.line = ask.line;
    Job job = jobs_.read(own, live_.get());
    if (job.scored) throw Failure("ppl: not in a batch slot", true);
    job.slot = ask.slot;
    if (!make_way()) return emit_text("BWAIT " + std::to_string(ask.slot) + "\n");   // it asks again after the next end
    Report r;
    const bool goes_on = open(job, r);
    if (!goes_on) tell_end(job, r);
    emit_text(yield_line(pipe_.yield_wanted(), r) + done_line(r) + "BADM " + std::to_string(ask.slot) + (goes_on ? " 2\n" : " 0\n"));
    if (!goes_on) return;
    tell_work("prompt");
    Writing w = writer_.begin(job);
    running_.push_front({std::move(job), std::move(w), std::move(r), Clock::now(), nullptr, false, false});
    ran_ = 0;
}

/// The card for a new request, which may go on from a checkpoint of the conversation there; false when that has to stay.
bool Server::make_way() {
    if (!running_.empty() && !running_.front().aside && running_.front().copy) parking_.bring_checkpoints(*running_.front().copy, checkpoints_);
    return set_aside();
}

/// The slot's conversation on the card goes to RAM; false when that has no room for it.
bool Server::set_aside() {
    if (running_.empty() || running_.front().aside) return true;
    Running& now = running_.front();
    return now.aside = parking_.lift({now.w.reply.held, now.job.prompt.images, now.job.prompt.steered}, checkpoints_, now.copy);
}

/// It comes back, exactly as it was; its checkpoints stay in the copy, which nothing else needs before its end.
void Server::take_card(Running& r) {
    if (live_) parking_.park(*live_, checkpoints_, 0, 0), live_.reset();
    checkpoints_.clear();
    const int64_t at = parking_.restore(*r.copy, false);
    if (at == 0) throw Failure("the conversation of a batch slot does not fit its caches any more");
    r.aside = false;
    engine_.steer(r.job.prompt.steered);
    engine_.read(nullptr, 0, at, 0, r.job.overlays, {}, {});   // (its pictures' places)
    writer_.take_over(r.job);
}

/// One window of the reply whose turn it is.
void Server::turn() {
    const Busy busy("batch");
    Running& now = running_.front();
    if (now.aside) take_card(now);
    const Clock::time_point t0 = Clock::now();
    if (!now.stopped) writer_.step(now.job, now.w);
    ran_ += ms_since(t0);
    ram_.shed();
    Reply& r = now.w.reply;
    if (r.finish == nullptr && ram_.critical()) r.finish = "room";
    if (r.finish == nullptr && now.stopped) r.finish = "cancel";
    if (r.finish != nullptr) return end_slot();
    if (running_.size() < 2 || !turn_is_over(ran_, change_)) return;
    ran_ = 0;
    const Clock::time_point t1 = Clock::now();
    const bool first = !now.copy;   // which takes the whole conversation, once
    if (!set_aside()) return;       // it goes on until another one ends
    running_.push_back(std::move(running_.front()));
    running_.pop_front();
    take_card(running_.front());
    if (!first) change_ = ms_since(t1);
}

void Server::end_slot() {
    Running now = std::move(running_.front());
    running_.pop_front();
    ran_ = 0;
    now.r.decode_ms = ms_since(now.from);
    Text held = close_reply(now.job, now.w, now.r);
    if (now.copy) parking_.bring_checkpoints(*now.copy, checkpoints_);
    if (o_.prompt_cache > 0) live_ = std::make_unique<Text>(std::move(held));
    tell_work("decode");
    ram_.forget();   // the client is told by the reply's end
    tell_end(now.job, now.r);
    emit_text(slot_done_line(now.job.slot, now.r));
}

void Server::stop_slot(int slot) {
    const auto at = std::find_if(running_.begin(), running_.end(), [&](const Running& r) { return r.job.slot == slot; });
    if (at == running_.end()) return;
    at->stopped = true;
    if (at != running_.begin()) std::rotate(running_.begin() + 1, at, at + 1), ran_ = kOver;   // the next turn is its end
}

// ---- the conversation it goes on from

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
int64_t Server::read(const Job& j, Report& r, Clock::time_point t0) {
    const int64_t from = r.reused, n = (int64_t) j.prompt.ids.size(), last = n - 1, rows = std::max<int64_t>(0, last - from);
    int64_t reached = from;
    bool between = false, gives_way = false;   // two groups of rows; to a shorter prompt
    const auto progress = [&](int64_t done) {
        reached = from + done, between = true;
        emit_text(progress_line(reached, from, n, ms_since(t0)));
        core::progress_beat();
    };
    Stops stops;
    if (o_.prompt_cache > 0) {
        for (const int64_t s : stop_positions(turn_stops(j.prompt, from, j.ask.reply, ids_, o_.prompt_cache_root)))
            if (s > from && s <= last) stops.at.push_back(s);
        stops.at = spaced_stops(stops.at, from, last, f_.keep_every, checkpoints_.most() - 1);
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
    const auto ends = [&] {
        gives_way = std::exchange(between, false) && pipe_.yield_wanted() >= 0 && !stops.at.empty() && stops.at.front() <= reached;
        return gives_way || halted();
    };
    try {
        engine_.read(j.prompt.ids.data() + from, rows, from, rows, j.overlays, stops, {progress, ends});
    } catch (const Failure&) {
        const bool wanted = gives_way || halted();
        keep_reached(wanted ? reached : 0);
        if (!wanted) throw;
        if (gives_way) r.yielded = fall_back(j.prompt);
        return std::clamp<int64_t>(reached - from, 0, n - from);
    }
    if (reached < from + rows) progress(rows);
    keep_reached(last);
    return n - from;
}

/// The conversation is the deepest checkpoint's of `prompt` again; its position.
int64_t Server::fall_back(const Text& prompt) {
    const Resume to = resume_point(nullptr, checkpoints_.held(), prompt);
    live_ = std::make_unique<Text>(*checkpoints_.held()[(size_t) to.checkpoint]);
    engine_.load_state(to.at, checkpoints_.use(to.checkpoint));
    return to.at;
}

// ---- its reply

/// Writes the reply; what the engine's caches hold after it.
Text Server::write(Job& j, Report& out) {
    Writing w = writer_.begin(j);
    while (w.reply.finish == nullptr) {
        writer_.step(j, w);
        ram_.shed();
        if (w.reply.finish == nullptr && halted()) w.reply.finish = "cancel";
    }
    return close_reply(j, w, out);
}

Text Server::close_reply(const Job& j, Writing& w, Report& out) const {
    Reply& r = w.reply;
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
