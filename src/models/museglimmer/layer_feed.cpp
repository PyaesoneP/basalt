// src/models/museglimmer/layer_feed.cpp - see layer_feed.hpp.
#include "models/museglimmer/layer_feed.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::museglimmer {

LayerFeed::~LayerFeed() {
    if (stream_) cudaStreamSynchronize(stream_);
    for (std::vector<cudaEvent_t>* v : {&copied_, &used_})
        for (cudaEvent_t e : *v)
            if (e) cudaEventDestroy(e);
    if (start_) cudaEventDestroy(start_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool LayerFeed::open(std::vector<uint8_t*> bufs, const uint8_t* host, uint64_t bytes, int first, int last, std::string& err) {
    copied_.assign(bufs.size(), nullptr);
    used_.assign(bufs.size(), nullptr);
    bool ok = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&start_, cudaEventDisableTiming) == cudaSuccess;
    for (size_t b = 0; b < bufs.size() && ok; ++b)
        ok = cudaEventCreateWithFlags(&copied_[b], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&used_[b], cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        err = "cannot create the stream that copies the layers in RAM";
        return false;
    }
    bufs_ = std::move(bufs);
    host_ = host, bytes_ = bytes, first_ = first, last_ = last;
    return true;
}

void LayerFeed::copy(int l) {
    const size_t b = buffer_of(l);
    cudaMemcpyAsync(bufs_[b], host_ + (uint64_t) (l - first_) * bytes_, bytes_, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(copied_[b], stream_);
}

void LayerFeed::begin(int from, cudaStream_t st) {
    from_ = from;
    if (from >= last_) return;
    cudaEventRecord(start_, st);   // after the pass before this one, which read the same buffers
    cudaStreamWaitEvent(stream_, start_, 0);
    for (int l = from; l < std::min(last_, from + (int) bufs_.size()); ++l) copy(l);
}

const uint8_t* LayerFeed::take(int l, cudaStream_t st) {
    const size_t b = buffer_of(l);
    cudaStreamWaitEvent(st, copied_[b], 0);
    return bufs_[b];
}

void LayerFeed::release(int l, cudaStream_t st) {
    const int next = l + (int) bufs_.size();
    if (next >= last_) return;
    const size_t b = buffer_of(l);
    cudaEventRecord(used_[b], st);
    cudaStreamWaitEvent(stream_, used_[b], 0);
    copy(next);
}

}  // namespace basalt::models::museglimmer
