// src/next/act/checkpoints.hpp - the running states of earlier positions of the conversation, in page-locked RAM.
//
// The rows a conversation wrote stay in the engine's caches; the state that changes with every row does not, so going back
// to an earlier position takes a copy of it from there.
//
// Threads: the caller's alone.
#pragma once

#include "next/act/device.hpp"
#include "next/data/prompt.hpp"

#include <vector>

namespace basalt::next {

class Checkpoints {
public:
    /// Room for `most` states of `bytes`, and for one more while it is saved. `most_blocks`: what there is RAM for in all.
    Checkpoints(size_t bytes, int64_t most, int64_t most_blocks);

    int64_t most() const { return most_; }
    /// A block for a state that is about to be saved; keep() or give_back() ends it. One kept leaves for it where the RAM is
    /// used up.
    uint8_t* take();
    /// The state in `block` is the conversation `held`; one kept over the most leaves.
    void keep(Text held, uint8_t* block);
    void give_back(uint8_t* block);

    /// What each one holds, in the order kept.
    std::vector<const Text*> held() const;
    /// The state of one that a request goes on from.
    const uint8_t* use(int index);
    /// Only those whose tokens `prompt` starts with, up to `at` of them.
    void keep_below(const Text& prompt, int64_t at);
    void clear() { while (!kept_.empty()) drop(0); }
    size_t size() const { return kept_.size(); }
    const uint8_t* state(size_t index) const { return kept_[index].state; }

private:
    struct Kept {
        Text held;
        uint8_t* state = nullptr;
        uint64_t used = 0;
    };
    void drop(size_t index);
    std::vector<uint64_t> used() const;

    size_t bytes_;
    int64_t most_, most_blocks_;
    std::vector<Region> blocks_;
    std::vector<uint8_t*> free_;
    std::vector<Kept> kept_;
    uint64_t clock_ = 0;
};

}  // namespace basalt::next
