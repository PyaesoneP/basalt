// src/next/act/job.hpp - a request under way: what it asks for, and its reply so far.
#pragma once

#include "basalt/program/grammar/guard.hpp"
#include "next/data/engine.hpp"
#include "next/data/picture.hpp"
#include "next/data/prompt.hpp"
#include "next/data/reply.hpp"
#include "next/data/report.hpp"
#include "next/data/request.hpp"

#include <chrono>
#include <memory>
#include <vector>

namespace basalt::next {

/// A request with what its line only names.
struct Job {
    Request ask;
    Text prompt;
    Pictures pictures;
    std::vector<Overlay> overlays;   // into `pictures`
    std::unique_ptr<program::grammar::Guard> grammar;
    bool scored = false;             // in place of a reply
    int64_t want = 0;
    int slot = -1;                   // the batch slot it was given (-1: none, it has the engine to itself)
};

/// Its reply.
struct Writing {
    Reply reply;
    Drawing how;
    Relaxed rule;
    bool calling = false;            // inside a tool call
    Drafts drafts;                   // for the next window
    std::chrono::steady_clock::time_point launched;   // the last window
    std::vector<WidthTally> widths;
};

}  // namespace basalt::next
