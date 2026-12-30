// src/next/act/jobs.hpp - a request's line read into what it asks for: its prompt's tokens, grammar, pictures, scoring.
//
// Threads: the caller's.
#pragma once

#include "next/act/job.hpp"
#include "next/act/pipe.hpp"
#include "next/act/texts.hpp"
#include "next/data/options.hpp"

namespace basalt::next {

class JobReader {
public:
    JobReader(const EngineFacts& facts, const Options& o, const TokenIds& ids, Texts& texts, Pipe& pipe)
        : f_(facts), o_(o), ids_(ids), texts_(texts), pipe_(pipe) {}

    /// The request in `c`; refused with a Failure. `live`: the conversation whose reply it may go on from, null without one.
    Job read(const Command& c, const Text* live);

private:
    void read_prompt_ids(const Command& c, Job& j);
    void begin_grammar(Job& j);
    void place(Job& j);
    void begin_score(Job& j);
    void respell(Job& j, const Text& live);

    const EngineFacts& f_;
    const Options& o_;
    const TokenIds& ids_;
    Texts& texts_;
    Pipe& pipe_;
};

}  // namespace basalt::next
