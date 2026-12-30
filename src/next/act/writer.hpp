// src/next/act/writer.hpp - replies written window by window: drafts chosen, rows drawn, held to a grammar, tokens sent.
//
// Threads: the caller's.
#pragma once

#include "next/act/drafting.hpp"
#include "next/act/engine.hpp"
#include "next/act/job.hpp"
#include "next/act/window_log.hpp"
#include "program/serve/console_stats.hpp"

#include <vector>

namespace basalt::next {

class Writer {
public:
    Writer(Engine& engine, const Options& o, const TokenIds& ids);

    /// The reply to a prompt whose rows but the last token's are in the engine's caches.
    Writing begin(const Job& j);
    /// The engine draws as the reply wants from here on: again, when another one was written since its last window.
    void take_over(const Job& j);
    /// Its next window: the tokens go out, and the drafts for the one after it are made meanwhile.
    void step(Job& j, Writing& s);

    program::serve::ConsoleStats& console() { return console_; }
    void tell_console(bool now);

private:
    Window run(const Job& j, Writing& s, Drawn& drawn);
    int hold_to_grammar(Job& j, const Reply& r, const Window& w, std::vector<int32_t>& picks, int last, bool& dead);
    Relaxed relaxed_rule(const Job& j) const;
    Drafting& drafting(const Job& j) { return drafting_[(size_t) std::max(j.slot, 0)]; }
    program::serve::LookupCounts lookups() const;

    Engine& engine_;
    const EngineFacts& f_;
    const Options& o_;
    const TokenIds& ids_;
    std::vector<Drafting> drafting_;   // a slot's own; the first one's for a request without a slot
    WindowLog log_;
    program::serve::ConsoleStats console_;
};

}  // namespace basalt::next
