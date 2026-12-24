// src/models/museglimmer/lifted_layers.cpp - see lifted_layers.hpp.
#include "models/museglimmer/lifted_layers.hpp"

#include "basalt/core/vmm.hpp"

#include <mutex>

namespace basalt::models::museglimmer {

bool LiftedLayers::open(const uint8_t* host, uint64_t bytes, int layers, std::string& err) {
    if (!core::vmm::supported()) return true;
    if (!range_.open(bytes * (uint64_t) layers, err, 1)) return false;
    if (range_.plain()) {
        err = "no address range for the layers in RAM";
        return false;
    }
    host_ = host, bytes_ = bytes, layers_ = layers;
    return true;
}

// The range back to `count_` layers and its account to what stays mapped.
void LiftedLayers::shrink() {
    range_.trim((uint64_t) count_ * bytes_);
    const uint64_t now = counted(range_.backed());
    if (now < taken_) pool_->pool.give(taken_ - now);
    taken_ = now;
}

bool LiftedLayers::raise(uint64_t room, uint64_t keep_free, cudaStream_t st) {
    if (count_ >= layers_ || pool_ == nullptr || !range_.usable()) return false;
    const uint64_t want = (uint64_t) (count_ + 1) * bytes_;
    const std::lock_guard<std::mutex> lk(pool_->mu);
    const uint64_t take = counted(range_.backed() + range_.growth(want)) - taken_;
    if (pool_->pool.free() < take + room + pool_->reservoir.free_bytes() || !pool_->pool.take(take)) return false;
    taken_ += take;
    std::string short_of;   // the card has less free than the pool counts: the layer stays in RAM
    if (!range_.ensure(want, keep_free, short_of, st) ||
        cudaMemcpyAsync(range_.data() + (uint64_t) count_ * bytes_, host_ + (uint64_t) count_ * bytes_, bytes_,
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        shrink();
        return false;
    }
    ++count_, ++moves_;
    return true;
}

bool LiftedLayers::lower() {
    if (count_ == 0) return false;
    const std::lock_guard<std::mutex> lk(pool_->mu);
    --count_, ++moves_;
    shrink();
    return true;
}

}  // namespace basalt::models::museglimmer
