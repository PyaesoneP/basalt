// src/models/museglimmer/layer_feed.hpp - the layers a card has no room for (--ple-io ram): each pass copies their matrices from
// page-locked RAM into a few layer-sized buffers on the card, on a stream of its own, so a layer's copy runs while the
// layers before it compute.
//
// A pass calls begin() once, then take() and release() around each such layer, in order. Buffer b holds layers
// from + b, from + b + n, ... of the pass: its next copy starts once the layer in it is released. Every wait is an event
// between the two streams, so a pass is captured into one graph like any other work of its stream. Passes follow each
// other on one stream, or the caller waits for one before it starts the next.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class LayerFeed {
public:
    LayerFeed() = default;
    ~LayerFeed();
    LayerFeed(const LayerFeed&) = delete;
    LayerFeed& operator=(const LayerFeed&) = delete;

    /// Layers first .. last - 1, `bytes` each, lie end to end from `host`; `bufs` are the buffers on the current device (the
    /// caller's, `bytes` each).
    bool open(std::vector<uint8_t*> bufs, const uint8_t* host, uint64_t bytes, int first, int last, std::string& err);
    bool active() const { return !bufs_.empty(); }
    /// A pass on `st` that copies layers from .. last - 1: the first ones start now.
    void begin(int from, cudaStream_t st);
    /// The buffer that holds layer l for the work queued on `st` from here on.
    const uint8_t* take(int l, cudaStream_t st);
    /// Everything on `st` that reads layer l is queued: its buffer takes the pass's next layer after it.
    void release(int l, cudaStream_t st);

private:
    void copy(int l);
    size_t buffer_of(int l) const { return (size_t) (l - from_) % bufs_.size(); }
    std::vector<uint8_t*> bufs_;
    std::vector<cudaEvent_t> copied_, used_;   // per buffer
    cudaEvent_t start_ = nullptr;
    cudaStream_t stream_ = nullptr;            // the copies
    const uint8_t* host_ = nullptr;
    uint64_t bytes_ = 0;
    int first_ = 0, last_ = 0, from_ = 0;
};

}  // namespace basalt::models::museglimmer
