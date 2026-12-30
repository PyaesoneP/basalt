// src/next/data/program.hpp - a piece of the card's work as data: launches, copies and stream joins in order.
//
// Every address and number in a step is fixed when the program is built. What changes between two runs of the same
// program is data the card reads from a buffer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace basalt::next {

enum class Op : uint8_t { Launch, Copy, Fill, Signal, Wait };
enum class Way : uint8_t { CardToCard, HostToCard, CardToHost };

constexpr size_t kMaxArgs = 320;

/// A kernel function and the bytes of its arguments but the stream.
struct Launch {
    void (*call)(const void* args, void* stream);
    alignas(16) unsigned char args[kMaxArgs];
};
/// `rows` pieces of `bytes` each, their starts `to_pitch` and `from_pitch` apart.
struct Copy {
    void* to;
    const void* from;
    size_t bytes, rows, to_pitch, from_pitch;
    Way way;
};
struct Fill {
    void* to;
    size_t bytes;
    int value;
};

/// When a launch step's kernels may start (pdl.hpp): once the stream's earlier work is done, or during the tail of the
/// kernel before each. OverlapInner: the step's first one waits, since what is before it is a copy, a wait or no such kernel.
enum class Start : uint8_t { After, Overlap, OverlapInner };

/// One step on stream `stream`. Signal marks `event` once the stream reaches it, Wait holds the stream until then.
struct Step {
    Op op;
    uint8_t stream;
    Start start;
    uint16_t event;
    std::string_view name;   ///< the kernel's, empty for the others
    union {
        Launch launch;
        Copy copy;
        Fill fill;
    };
};

using Program = std::vector<Step>;

}  // namespace basalt::next
