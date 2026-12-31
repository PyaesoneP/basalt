// src/next/act/device.hpp - the card: its streams, events and memory, and the programs run on it.
//
// One thread drives a Device (the one that opened it). Another thread may only run a program on a stream that no other
// thread uses, after use_here().
#pragma once

#include "basalt/core/graph.hpp"
#include "next/act/failure.hpp"
#include "next/data/program.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <vector>

namespace basalt::next {

/// Throws a Failure naming `what` when a CUDA call failed.
void check(cudaError_t e, const char* what);
/// The calling thread's card.
int card_in_use();

enum class Host { Pinned, Mapped };

/// A block of memory freed with its owner. A mapped block's device address is its host address.
class Region {
public:
    Region() = default;
    static Region on_card(uint64_t bytes, const char* what);
    static Region on_host(uint64_t bytes, Host kind, const char* what);
    Region(Region&& o) noexcept { *this = static_cast<Region&&>(o); }
    Region& operator=(Region&& o) noexcept;
    ~Region();
    uint64_t at() const { return (uint64_t) p_; }
    template <class T = uint8_t> T* as() const { return static_cast<T*>(p_); }
    uint64_t bytes() const { return bytes_; }
    explicit operator bool() const { return p_ != nullptr; }

private:
    void* p_ = nullptr;
    uint64_t bytes_ = 0;
    bool host_ = false;
};

/// The streams and events a card has, by index.
struct Lanes {
    int streams = 1, events = 0;
    std::set<int> urgent = {}, idle = {};   ///< streams whose waiting work goes before the others', and after it
    bool in_graphs = false;                 ///< so also inside a recorded program
};
/// How a program is replayed: on which stream, and whether it is recorded before its first run. One the calling thread
/// serves while it runs must be: launched step by step it could fill the launch queue before anyone answers it.
struct Replay {
    int stream = 0;
    bool at_once = false;
};

class Device {
public:
    explicit Device(Lanes lanes);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    /// Launches the program's steps in order and returns without waiting for them.
    void run(const Program& p);
    /// The program of `key`: launched step by step the first time, recorded as a graph the second, replayed after.
    /// `build` is called only for the first two.
    void play(uint64_t key, const std::function<Program()>& build, Replay how = {});
    /// Copies `bytes` of `from` to the card on stream 0, in order with its other work; `from` is free again on return.
    void upload(void* to, const void* from, size_t bytes);
    /// Waits until everything launched on the stream is done; throws what went wrong in it.
    void finish(int stream);
    void finish_all();
    /// Whether the stream still has work, which is on its way to the card from then on; throws what went wrong in it.
    bool busy(int stream) const;
    /// Waits until the last Signal of the event is reached.
    void reach(int event);
    cudaStream_t stream(int i) const { return streams_[(size_t) i]; }
    /// Makes this card the calling thread's.
    void use_here() const;
    static uint64_t free_bytes();
    /// What has to stay free for what the driver and the libraries take after the start. A card filled to the brim may page,
    /// and a page-in under a window that waits for the host stalls it.
    static uint64_t least_free();

private:
    int card_ = 0;
    bool priorities_ = false;
    std::vector<cudaStream_t> streams_;
    std::vector<cudaEvent_t> events_;
    std::map<uint64_t, core::CapturedGraph> graphs_;
    std::set<uint64_t> seen_;
    // uploads wait in one half of a page-locked block while the other half's are copied
    static constexpr size_t kHalf = 1 << 20;
    Region block_;
    cudaEvent_t copied_[2] = {};
    int half_ = 0;
    size_t used_ = 0;
};

}  // namespace basalt::next
