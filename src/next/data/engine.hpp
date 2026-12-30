// src/next/data/engine.hpp - what a model's engine is asked for and what it answers.
#pragma once

#include "basalt/kernels/sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::next {

/// How windows take the model's drafts.
struct DraftRule {
    int most = 0;              ///< the drafter makes at most
    bool by_time = true;       ///< as many as pay by the windows' measured times; else as long as all of them together are likely
    float caution = 1;         ///< how much likelier than usual that has to be
    bool repeats = false;      ///< also what followed an earlier repeat of the text
};

/// What the shared code has to know of a started model.
struct EngineFacts {
    int64_t context = 0;       ///< positions a conversation can have
    int vocab = 0, width = 0;  ///< width: floats of a token's embedding row (a picture's rows have the same)
    int max_window = 1;        ///< rows of a window: the last token and its drafts
    DraftRule drafts;
    size_t state_bytes = 0;    ///< the running state a checkpoint holds
    std::string info;          ///< what a client is told of it: key=value words
    std::string steering{};    ///< the control vector it was started with (empty: none)
    std::string chosen{};      ///< what the start chose for options left out: "name value, name value"
    std::string parked_as{};   ///< what the bytes of its caches and states depend on beside the pack (empty: they are not parked)
    int64_t keep_every = 0;    ///< rows of a prompt after which its state is kept, besides at its turns (0: there alone)
    int64_t index_step = 1;    ///< positions a row of a cache's index stands for
};

/// The routed experts since the start, by where they ran, and what they were read from.
struct ExpertUse {
    int64_t card = 0, all = 0;            ///< computed on the card from its VRAM; by the card or the CPU
    int64_t offloaded = 0;                ///< read by the card over PCIe: not in `all`
    int64_t ram_blobs = 0, file_blobs = 0;   ///< blobs the CPU took from the engine's RAM copy, from the file
    double file_mb = 0;
};

/// What the experts hold of the card and the RAM.
struct ExpertMemory {
    int64_t slots = 0, slots_most = 0;    ///< experts the card has room for, and at the start
    uint64_t card = 0, card_most = 0;     ///< the bytes of those
    uint64_t ram = 0;                     ///< the RAM copy's
};

/// How a window's rows are drawn. `how.counter`: the draw index of its first row; `history`: the tokens the penalties count,
/// how.penalty_last_n a row; `drafts`: tokens whose chance is wanted too, the one after each row but the last.
struct Drawing {
    kernels::SamplerParams how;
    const int32_t* history = nullptr;
    const int32_t* drafts = nullptr;
};

/// What a window's rows drew, there until the next window: `picks`, and `chances`, how likely each row was to draw the draft
/// after it (null: not asked for).
struct Drawn {
    const int32_t* picks = nullptr;
    const float* chances = nullptr;
};

/// What the drafter made: the last one may be too unlikely to verify.
struct Drafts {
    std::vector<int32_t> tokens;
    std::vector<float> chance;   ///< the drafter's own for each
};

/// Rows [pos, pos + rows) of a prompt whose streams come from RAM in place of their tokens' embeddings (a picture's).
struct Overlay {
    int64_t pos = 0;
    int rows = 0;
    const float* from = nullptr;
    int line = 1;   ///< rows of a line of the picture
};

/// The rows a read passes on the way whose running state is kept: positions inside it, each with state_bytes of RAM.
struct Stops {
    std::vector<int64_t> at;
    std::vector<uint8_t*> to;
};

}  // namespace basalt::next
