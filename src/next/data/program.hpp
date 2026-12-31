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

constexpr size_t kMaxArgs = 1280;

/// The card's streams and events by index, as the kernel functions take them.
struct Handles {
    void* const* streams;
    void* const* events;
};
/// Among a kernel's arguments: the step's own stream, another one, or an event.
struct Handle {
    enum Kind : uint8_t { Here, Stream, Event } kind = Here;
    uint16_t index = 0;
};
constexpr Handle kHere{};
constexpr Handle stream_at(int i) { return {Handle::Stream, (uint16_t) i}; }
constexpr Handle event_at(int i) { return {Handle::Event, (uint16_t) i}; }

/// A kernel function and the bytes of its arguments.
struct Launch {
    void (*call)(const void* args, int stream, const Handles& h);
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
