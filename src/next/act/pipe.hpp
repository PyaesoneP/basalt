// src/next/act/pipe.hpp - the server's lines, read on a thread of their own so that a STOP reaches a request that runs.
//
// Text after a command is tokenized there, and a prompt to hold is answered there at once.
//
// Threads: the reader's own; every member below is for the caller's.
#pragma once

#include "next/act/texts.hpp"
#include "next/data/prompt.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::next {

/// A command line; one that came with text has its tokens in `ids`, or why there are none in `error`.
struct Command {
    std::string line;
    bool text = false;
    std::vector<int32_t> ids;
    std::string error;
    uint64_t number = 0;
};

class Pipe {
public:
    /// Holds up to `most_held` prompts; the oldest leaves for one more. `texts` stays the reader's to tokenize with.
    Pipe(Texts& texts, size_t most_held);
    ~Pipe();
    Pipe(const Pipe&) = delete;
    Pipe& operator=(const Pipe&) = delete;

    /// Waits for the next command; false when the input has ended.
    bool next(Command& out);
    /// Waits for one at most `wait`; whether none came, with the input still open.
    bool quiet(std::chrono::milliseconds wait);
    /// Whether a STOP came behind the command that next() gave last, or the input ended.
    bool stopped() const { return stop_ >= current_ || lost_; }
    /// The slot whose prompt read was asked behind it to give way to a shorter one (-1: none).
    int yield_wanted() const { return yield_at_ >= current_ ? yield_.load() : -1; }

    /// The tokens of a held prompt; false when there is none by that number.
    bool held(uint64_t handle, std::vector<int32_t>& ids);
    void release(uint64_t handle);

private:
    void listen();
    bool fill();   // more of the input into rest_; false at its end
    bool take_line(std::string& line);
    Command take_text(const std::string& line);
    void hold(std::vector<int32_t> ids);
    void queue(Command c);

    Texts& texts_;
    size_t most_held_;
    std::string rest_;   // the reader's: read, not taken yet
    std::atomic<bool> lost_{false}, ending_{false};
    std::atomic<uint64_t> stop_{0}, yield_at_{0};   // the number of the last command queued before each
    std::atomic<int> yield_{-1};
    uint64_t queued_ = 0, current_ = 1;   // numbers from 1: the reader's last one, the caller's
    std::mutex mu_;      // what follows
    std::condition_variable came_;
    std::deque<Command> commands_;
    std::map<uint64_t, std::vector<int32_t>> held_;
    uint64_t handles_ = 0;
    std::thread reader_;
};

}  // namespace basalt::next
