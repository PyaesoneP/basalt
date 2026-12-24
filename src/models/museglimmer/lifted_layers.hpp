// src/models/museglimmer/lifted_layers.hpp - the layers in RAM (--ple-io ram) that the card holds for as long as the
// conversations leave room: the first of them, copied up into one fixed address range while the KV pool has room and
// dropped, the last first, when a cache needs it. The copy in RAM stays, so dropping one writes nothing back.
//
// The bytes count in the KV pool, past `extra` bytes kept free beside it for others who take them back (lower) first.
// Only the serving thread raises, lowers and reads these layers.
#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/pooled_kv.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::models::museglimmer {

class LiftedLayers {
public:
    /// `layers` layers of `bytes` each, end to end from `host`. Without virtual memory management none is ever raised.
    bool open(const uint8_t* host, uint64_t bytes, int layers, std::string& err);
    /// The pool the layers' bytes count in, and the bytes beside its budget they may take first.
    void budget(core::SharedKvPool* pool, uint64_t extra) { pool_ = pool, extra_ = extra; }
    int count() const { return count_; }
    /// Changes with every raise and lower: a graph captured before reads the layers where they were.
    uint64_t moves() const { return moves_; }
    const uint8_t* at(int i) const { return range_.data() + (uint64_t) i * bytes_; }
    /// One more layer on the card, copied on `st`, while the pool keeps `room` bytes and the card `keep_free`.
    bool raise(uint64_t room, uint64_t keep_free, cudaStream_t st);
    /// The last raised layer's bytes back to the pool, once the device is idle; false when none is raised.
    bool lower();

private:
    uint64_t counted(uint64_t backed) const { return backed > extra_ ? backed - extra_ : 0; }
    void shrink();
    core::ElasticArray range_;
    core::SharedKvPool* pool_ = nullptr;
    const uint8_t* host_ = nullptr;
    uint64_t bytes_ = 0, extra_ = 0, taken_ = 0, moves_ = 0;
    int layers_ = 0, count_ = 0;
};

}  // namespace basalt::models::museglimmer
