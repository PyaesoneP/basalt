// src/next/act/pipe.cpp - see pipe.hpp.
#include "next/act/pipe.hpp"

#include "basalt/platform/process.hpp"
#include "basalt/protocol.hpp"
#include "next/calc/options.hpp"
#include "next/calc/request.hpp"
#include "next/calc/turns.hpp"

#include <cerrno>
#include <utility>

namespace basalt::next {

Pipe::Pipe(Texts& texts, size_t most_held) : texts_(texts), most_held_(most_held), reader_([this] { listen(); }) {}

Pipe::~Pipe() {
    ending_ = true;
    reader_.join();
}

// read(2) and not a stdio stream: exit() would wait for the lock a blocked getline holds. The wait is cut in slices so that
// the end of this object ends the thread.
bool Pipe::fill() {
    char bytes[4096];
    for (;;) {
        while (!platform::pipe_wait_readable(0, 100))
            if (ending_) return false;
        const std::ptrdiff_t n = (std::ptrdiff_t) platform::pipe_read(0, bytes, sizeof bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n > 0) rest_.append(bytes, (size_t) n);
        return n > 0;
    }
}

bool Pipe::take_line(std::string& line) {
    size_t end;
    while ((end = rest_.find('\n')) == std::string::npos)
        if (!fill()) {   // a last line without its end
            line = std::exchange(rest_, {});
            return !line.empty();
        }
    line = rest_.substr(0, end);
    rest_.erase(0, end + 1);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

Command Pipe::take_text(const std::string& line) {
    const TextHeader h = read_text_header(line);
    Command c{h.command + " @", true, {}, h.error, 0};
    if (!c.error.empty()) return c;
    while (rest_.size() < (size_t) h.bytes)
        if (!fill()) return c.error = "the prompt text was cut short", c;
    const std::string text = rest_.substr(0, (size_t) h.bytes);
    rest_.erase(0, (size_t) h.bytes);
    std::vector<program::Tokenizer::Span> plain;
    for (const auto& [from, to] : h.plain) plain.push_back({from, to});
    if (!texts_.no_text.empty()) c.error = texts_.no_text;
    else if (!texts_.tokenizer.encode(text, h.control_tokens, plain, c.ids, c.error)) c.error = "tokenizer: " + c.error;
    else if (c.ids.empty()) c.error = "empty prompt";
    return c;
}

void Pipe::hold(std::vector<int32_t> ids) {
    const size_t n = ids.size();
    uint64_t handle;
    {
        const std::lock_guard lock(mu_);
        handle = ++handles_;
        while (held_.size() >= most_held_) held_.erase(held_.begin());   // one whose request never freed it
        held_[handle] = std::move(ids);
    }
    protocol::emit_text("PROMPT " + std::to_string(handle) + " " + std::to_string(n) + "\n");
}

void Pipe::queue(Command c) {
    const std::lock_guard lock(mu_);
    c.number = ++queued_;
    commands_.push_back(std::move(c));
    came_.notify_one();
}

void Pipe::listen() {
    std::string line;
    while (take_line(line)) {
        Command c;
        if (line == "STOP") {
            stop_ = queued_;
        } else if (line.starts_with("BYIELD ")) {
            yield_ = slot_named(line), yield_at_ = queued_;
        } else if (line.starts_with("PROMPTI")) {
            const size_t from = line.starts_with("PROMPTI img") ? 11 : 7;   // img: its pictures come with the request
            c.ids = read_ids(line.substr(from), c.error);
            if (c.error.empty()) hold(std::move(c.ids));
            else protocol::emit_text("PROMPT ERR bad request: " + c.error + "\n");
        } else if (!has_text(line)) {
            c.line = line;
            queue(std::move(c));
        } else {
            c = take_text(line);
            if (!line.starts_with("PROMPT ")) queue(std::move(c));
            else if (c.error.empty()) hold(std::move(c.ids));
            else protocol::emit_text("PROMPT ERR " + c.error + "\n");
        }
    }
    lost_ = true;
    const std::lock_guard lock(mu_);
    came_.notify_one();
}

bool Pipe::next(Command& out) {
    std::unique_lock lock(mu_);
    came_.wait(lock, [&] { return !commands_.empty() || lost_; });
    if (commands_.empty()) return false;
    out = std::move(commands_.front());
    commands_.pop_front();
    current_ = out.number;
    return true;
}

bool Pipe::quiet(std::chrono::milliseconds wait) {
    std::unique_lock lock(mu_);
    return !came_.wait_for(lock, wait, [&] { return !commands_.empty() || lost_; });
}

bool Pipe::held(uint64_t handle, std::vector<int32_t>& ids) {
    const std::lock_guard lock(mu_);
    const auto it = held_.find(handle);
    if (it == held_.end()) return false;
    ids = it->second;
    return true;
}

void Pipe::release(uint64_t handle) {
    const std::lock_guard lock(mu_);
    held_.erase(handle);
}

}  // namespace basalt::next
