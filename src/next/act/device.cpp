// src/next/act/device.cpp - see device.hpp.
#include "next/act/device.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/platform/system.hpp"
#include "next/data/memory.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace basalt::next {

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    (void) cudaGetLastError();
    throw Failure(std::string(what) + ": " + cudaGetErrorString(e));
}

int card_in_use() {
    int card = 0;
    check(cudaGetDevice(&card), "no card");
    return card;
}

Region Region::on_card(uint64_t bytes, const char* what) {
    Region r;
    if (bytes == 0) return r;
    check(cudaMalloc(&r.p_, bytes), what);
    r.bytes_ = bytes;
    return r;
}

Region Region::on_host(uint64_t bytes, Host kind, const char* what) {
    Region r;
    if (bytes == 0) return r;
    check(cudaHostAlloc(&r.p_, bytes, kind == Host::Mapped ? cudaHostAllocMapped | cudaHostAllocPortable : cudaHostAllocDefault), what);
    r.bytes_ = bytes;
    r.host_ = true;
    return r;
}

Region& Region::operator=(Region&& o) noexcept {
    std::swap(p_, o.p_);
    std::swap(bytes_, o.bytes_);
    std::swap(host_, o.host_);
    return *this;
}

Region::~Region() {
    if (p_ != nullptr) host_ ? cudaFreeHost(p_) : cudaFree(p_);
}

Device::Device(Lanes lanes)
    : card_(card_in_use()), priorities_(lanes.in_graphs), streams_((size_t) lanes.streams, nullptr), events_((size_t) lanes.events, nullptr) {
    int least = 0, greatest = 0;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "the card's stream priorities");
    for (int i = 0; i < lanes.streams; ++i)
        check(cudaStreamCreateWithPriority(&streams_[(size_t) i], cudaStreamNonBlocking,
                                           lanes.urgent.count(i) ? greatest : lanes.idle.count(i) ? least : 0),
              "cannot create a stream");
    for (cudaEvent_t& e : events_) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cannot create an event");
    for (cudaEvent_t& e : copied_) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cannot create an event");
    block_ = Region::on_host(2 * kHalf, Host::Pinned, "cannot page-lock the upload buffer");
}

Device::~Device() {
    for (cudaStream_t s : streams_)
        if (s) cudaStreamSynchronize(s);
    graphs_.clear();
    for (cudaEvent_t e : events_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : copied_)
        if (e) cudaEventDestroy(e);
    for (cudaStream_t s : streams_)
        if (s) cudaStreamDestroy(s);
}

void Device::run(const Program& p) {
    const Handles handles{(void* const*) streams_.data(), (void* const*) events_.data()};
    for (const Step& s : p) {
        const cudaStream_t st = streams_[s.stream];
        switch (s.op) {
        case Op::Launch: {
            const kernels::PdlScope overlap(s.start != Start::After, s.start == Start::OverlapInner);
            s.launch.call(s.launch.args, s.stream, handles);
            break;
        }
        case Op::Copy: {
            const Copy& c = s.copy;
            const cudaMemcpyKind way = c.way == Way::CardToCard ? cudaMemcpyDeviceToDevice
                                       : c.way == Way::HostToCard ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
            check(c.rows == 1 ? cudaMemcpyAsync(c.to, c.from, c.bytes, way, st)
                              : cudaMemcpy2DAsync(c.to, c.to_pitch, c.from, c.from_pitch, c.bytes, c.rows, way, st), "a copy");
            break;
        }
        case Op::Fill: check(cudaMemsetAsync(s.fill.to, s.fill.value, s.fill.bytes, st), "a fill"); break;
        case Op::Signal: check(cudaEventRecord(events_[s.event], st), "an event"); break;
        case Op::Wait: check(cudaStreamWaitEvent(st, events_[s.event], 0), "a stream's wait"); break;
        }
    }
    check(cudaGetLastError(), "a launch");
}

void Device::play(uint64_t key, const std::function<Program()>& build, Replay how) {
    std::string err;
    const cudaStream_t on = streams_[(size_t) how.stream];
    if (const auto it = graphs_.find(key); it != graphs_.end()) {
        if (!it->second.launch(on, err)) throw Failure(err);
        return;
    }
    if (!how.at_once && seen_.insert(key).second) return run(build());
    const Program p = build();
    core::CapturedGraph g;
    if (!g.begin(on, err)) throw Failure(err);
    run(p);
    if (!g.end(on, err, priorities_) || !g.launch(on, err)) throw Failure(err);
    graphs_.emplace(key, std::move(g));
}

void Device::upload(void* to, const void* from, size_t bytes) {
    for (size_t done = 0; done < bytes;) {
        if (used_ == kHalf) {
            check(cudaEventRecord(copied_[half_], streams_[0]), "an event");
            half_ ^= 1, used_ = 0;
            check(cudaEventSynchronize(copied_[half_]), "the card's work failed");
        }
        const size_t n = std::min(bytes - done, kHalf - used_);
        uint8_t* const at = block_.as() + (size_t) half_ * kHalf + used_;
        std::memcpy(at, (const uint8_t*) from + done, n);
        check(cudaMemcpyAsync((uint8_t*) to + done, at, n, cudaMemcpyHostToDevice, streams_[0]), "an upload");
        done += n, used_ += n;
    }
}

void Device::finish(int stream) { check(cudaStreamSynchronize(streams_[(size_t) stream]), "the card's work failed"); }

bool Device::busy(int stream) const {
    const cudaError_t e = cudaStreamQuery(streams_[(size_t) stream]);
    if (e != cudaErrorNotReady) check(e, "the card's work failed");
    return e == cudaErrorNotReady;
}

void Device::finish_all() {
    for (size_t i = 0; i < streams_.size(); ++i) finish((int) i);
}

void Device::reach(int event) { check(cudaEventSynchronize(events_[(size_t) event]), "the card's work failed"); }

void Device::use_here() const { check(cudaSetDevice(card_), "the card"); }

uint64_t Device::free_bytes() {
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "the card's free memory");
    return free;
}

uint64_t Device::least_free() { return (platform::gpu_memory_pages() ? 256 : 128) * kMiB; }

}  // namespace basalt::next
