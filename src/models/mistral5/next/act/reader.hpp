// src/models/mistral5/next/act/reader.hpp - a long prompt read layer by layer: the programs of calc/read run group after
// group, each layer's experts copied into the borrowed slots of the VRAM tier ahead of its pass.
//
// Threads: the caller's, beside the copier's readers.
#pragma once

#include "models/mistral5/next/act/experts.hpp"
#include "models/mistral5/next/act/model.hpp"
#include "models/mistral5/next/calc/read.hpp"
#include "next/act/engine.hpp"

namespace basalt::mistral5 {

class Reader {
public:
    /// Its card buffers in a region of its own, or in the head's memory (ReadPlace::InHead).
    Reader(next::Device& card, Experts& experts, Model& model, const MemoryPlan& plan);
    ~Reader();

    /// The groups of a read, and RAM for their rows. Throws a refused Failure when there is no room.
    std::vector<ReadGroup> prepare(int64_t pos, int64_t n, const std::vector<int64_t>& stops);
    /// Runs them: the conversation's caches and running state are then at the read's end. `one`: a scratch of one row;
    /// `stops`: RAM for the running state at each stop.
    void read(Card c, const Scratch& one, const std::vector<ReadGroup>& groups, const int32_t* tokens,
              const std::vector<Overlay>& pictures, const std::vector<uint8_t*>& stops, const next::ReadWatch& watch);

private:
    void run_group(const Card& c, const ReadPlan& r, const ReadGroup& g, const int32_t* tokens,
                   const std::vector<Overlay>& pictures, bool last, const next::ReadWatch& watch);
    void copy_experts(int layer, int next);

    next::Device& card_;
    Experts& experts_;
    Model& model_;
    bool in_head_;
    next::Region region_;
    ReadBuffers b_;
    core::KvArena rows_;                      // the group's rows between passes, in RAM
    std::vector<unsigned long long> slots_;   // the borrowed slots, expert e of a pass in slots_[e]
    int reading_ = -1;                        // the expert layer the copier reads
};

}  // namespace basalt::mistral5
