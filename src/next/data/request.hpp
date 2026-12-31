// src/next/data/request.hpp - what the server's lines ask for.
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::next {

/// GEN <max_new> [key=value ...] <ids>, or GENI <max_new> [key=value ...] <pictures> <ids>.
struct Request {
    int64_t max_new = 0;
    kernels::SamplerParams how;       ///< greedy without a temperature
    bool seeded = false;
    std::vector<float> bias;          ///< logit_bias: one a vocabulary entry, empty without one
    std::string grammar;              ///< the grammar's JSON
    int64_t reply = -1;               ///< the prompt's ids past the first N are the reply it goes on with (-1: none)
    int64_t made = -1;                ///< gprompt: the ids past the first N were generated under the grammar (-1: none)
    int logprobs = -1;                ///< each token's log probability and this many alternatives (-1: none)
    int clip = 0;                     ///< max_new is cut to the room the prompt leaves
    int chunk = -1, forced_rows = 3;  ///< ppl, ppl_t: this chunk of the reference scored, this many rows a window
    int64_t score = -1;               ///< the ids scored from this position on
    int score_top = 20;
    int steering = 1;                 ///< cvec: a loaded control vector applies
    double relaxed = -1;              ///< relax: in place of --relaxed-drafting (-1: that)
    std::string pictures;             ///< GENI: the file with the pictures' rows
    std::string prompt;               ///< the ids, or #<handle>[+ids] for a held prompt
    std::string error;                ///< why it is no request
};

/// Where a request names a held prompt in place of ids: #<handle>[+<id>,...].
struct HeldPrompt {
    uint64_t handle = 0;              ///< 0: it is none
    std::string more;                 ///< the ids that follow the prompt
};

/// The header of a command whose prompt follows as text: PROMPT, GENT, SGENT, BGENT.
struct TextHeader {
    std::string command;              ///< the command line that takes ids, without them; empty for PROMPT
    int64_t bytes = 0;                ///< of text after the line
    bool control_tokens = true;       ///< the text's control tokens are read as such
    std::vector<std::pair<size_t, size_t>> plain;   ///< the byte ranges where they are not
    std::string error;
};

}  // namespace basalt::next
