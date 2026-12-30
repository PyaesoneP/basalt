// src/next/data/reply.hpp - a reply while it is written.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::next {

struct Reply {
    std::vector<int32_t> held;     ///< the tokens the engine's caches hold once the last window's kept rows count
    int32_t token = 0;             ///< the next window's first, at position held.size()
    int64_t most = 0, sent = 0;    ///< tokens the reply may have, tokens sent
    uint64_t draws = 0;            ///< rows drawn that count: a row's draw is the same whatever the window's width
    int64_t windows = 0, offered = 0, accepted = 0;   ///< windows run, their drafts, the drafts that stood
    const char* finish = nullptr;  ///< "stop", "length", "cancel" or "error" once it has ended
};

/// The tokens of one window: rows 1 .. forced continue the prompt, the rest are drafts.
struct Window {
    std::vector<int32_t> tokens;
    int forced = 0;
    int rows() const { return (int) tokens.size(); }
    int drafts() const { return rows() - 1 - forced; }
};

/// What a window's picks come to: picks [first, first + count) are the reply's.
struct Sent {
    int first = 0, count = 0;
};

}  // namespace basalt::next
