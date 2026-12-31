// src/next/act/checkpoints.cpp - see checkpoints.hpp.
#include "next/act/checkpoints.hpp"

#include "next/calc/prompt.hpp"

#include <utility>

namespace basalt::next {

Checkpoints::Checkpoints(size_t bytes, int64_t most, int64_t most_blocks) : bytes_(bytes), most_(most), most_blocks_(most_blocks) {
    std::vector<uint8_t*> blocks;
    for (int64_t i = 0; most > 0 && i <= most; ++i) blocks.push_back(take());
    free_ = std::move(blocks);
}

uint8_t* Checkpoints::take() {
    if (free_.empty() && (int64_t) blocks_.size() >= most_blocks_ && !kept_.empty())
        drop((size_t) checkpoint_to_drop(used(), (int64_t) kept_.size()));
    if (free_.empty()) {   // a read that passes several stops saves them all before it keeps the first
        blocks_.push_back(Region::on_host(bytes_, Host::Pinned, "cannot page-lock a conversation checkpoint"));
        return blocks_.back().as();
    }
    uint8_t* const block = free_.back();
    free_.pop_back();
    return block;
}

void Checkpoints::keep(Text held, uint8_t* block) {
    if (const int leaves = checkpoint_to_drop(used(), most_); leaves >= 0) drop((size_t) leaves);
    kept_.push_back({std::move(held), block, ++clock_});
}

std::vector<uint64_t> Checkpoints::used() const {
    std::vector<uint64_t> out;
    for (const Kept& k : kept_) out.push_back(k.used);
    return out;
}

void Checkpoints::give_back(uint8_t* block) { free_.push_back(block); }

void Checkpoints::drop(size_t index) {
    give_back(kept_[index].state);
    kept_.erase(kept_.begin() + (std::ptrdiff_t) index);
}

std::vector<const Text*> Checkpoints::held() const {
    std::vector<const Text*> out;
    for (const Kept& k : kept_) out.push_back(&k.held);
    return out;
}

const uint8_t* Checkpoints::use(int index) {
    Kept& k = kept_[(size_t) index];
    k.used = ++clock_;
    return k.state;
}

void Checkpoints::keep_below(const Text& prompt, int64_t at) {
    for (size_t i = kept_.size(); i-- > 0;)
        if ((int64_t) kept_[i].held.ids.size() > at || !continues(kept_[i].held, prompt)) drop(i);
}

}  // namespace basalt::next
