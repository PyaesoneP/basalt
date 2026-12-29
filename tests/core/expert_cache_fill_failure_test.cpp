// A failed batch fill drains the copies already queued, so a slot handed back after the failure is never
// overwritten by a copy still in flight. Needs a CUDA device (exits 77 without one); the fault injection wraps
// the CUDA runtime calls, so the failure is deterministic.
#include "basalt/core/expert_cache.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(BASALT_TEST_FILL_FAILURE)
namespace {
struct FillFault {
    bool fail_wait;
    int copies = 0;
    int stream_waits = 0;
    int device_waits = 0;
};

FillFault* active_fault = nullptr;
std::atomic<bool> release_copy{true};

void CUDART_CB hold_copy(void*) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!release_copy.load() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}
}  // namespace

extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __real_cudaDeviceSynchronize();

extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t size, cudaMemcpyKind kind, cudaStream_t stream) {
    if (active_fault != nullptr && kind == cudaMemcpyHostToDevice) {
        const int copy = ++active_fault->copies;
        if (copy == 1) {
            const auto code = cudaLaunchHostFunc(stream, hold_copy, nullptr);
            if (code != cudaSuccess) return code;
        }
        if (copy == 2) return cudaErrorMemoryAllocation;
    }
    return __real_cudaMemcpyAsync(dst, src, size, kind, stream);
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (active_fault != nullptr) {
        const int wait = ++active_fault->stream_waits;
        if (active_fault->fail_wait && wait == 1) return cudaErrorInvalidValue;
        release_copy.store(true);
    }
    return __real_cudaStreamSynchronize(stream);
}

extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    if (active_fault != nullptr) {
        ++active_fault->device_waits;
        release_copy.store(true);
    }
    return __real_cudaDeviceSynchronize();
}
#endif

namespace {
int fail(const std::string& what) {
    std::fprintf(stderr, "expert_cache_fill_failure_test: %s\n", what.c_str());
    return 1;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
#if !defined(BASALT_TEST_FILL_FAILURE)
    std::puts("expert_cache_fill_failure_test: built without fault injection: skipped");
    return 77;
#else
    constexpr int64_t bytes = 4096;
    std::string err;
    basalt::core::ExpertCache cache;
    if (!cache.open(2, 1, 2, bytes, err)) return fail("open: " + err);
    uint8_t* source = nullptr;
    cudaStream_t reuse = nullptr;
    if (cudaHostAlloc((void**) &source, 2 * (size_t) bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaStreamCreateWithFlags(&reuse, cudaStreamNonBlocking) != cudaSuccess)
        return fail("could not allocate the fixture");
    std::memset(source, 0x52, 2 * (size_t) bytes);
    const std::vector<std::pair<int32_t, int32_t>> fills{{0, 0}, {1, 1}};   // (pick, slot)
    const std::vector<uint8_t> reused((size_t) bytes, 0xa6);
    const std::string expected_error =
        std::string("ExpertCache::fill_slot_queued: ") + cudaGetErrorString(cudaErrorMemoryAllocation);
    int rc = 0;
    for (bool fail_wait : {false, true}) {
        std::string ferr;
        FillFault fault{fail_wait};
        release_copy.store(false);
        active_fault = &fault;
        const bool ok = cache.fill_slots_queued(fills, [&](int32_t pick, int32_t slot, std::string& err) {
            return cache.fill_slot_queued(slot, source + (size_t) pick * (size_t) bytes, err, bytes);
        }, ferr);
        active_fault = nullptr;
        const auto pending = cudaStreamQuery(nullptr);
        const auto write = cudaMemsetAsync(cache.device_slot(0), 0xa6, (size_t) bytes, reuse);
        const auto reused_done = cudaStreamSynchronize(reuse);
        release_copy.store(true);
        const auto copy_done = cudaStreamSynchronize(nullptr);
        if (write != cudaSuccess || reused_done != cudaSuccess || copy_done != cudaSuccess)
            rc = fail("fixture failed to settle");
        else if (ok || fault.copies != 2 || ferr != expected_error)
            rc = fail("failed batch did not return the original copy error: " + ferr);
        else if (!cache.verify_slot(0, reused.data(), ferr, bytes))
            rc = fail("a failed batch overwrote a reused slot: " + ferr);
        else if (pending != cudaSuccess || fault.stream_waits != 1 || fault.device_waits != (fail_wait ? 1 : 0))
            rc = fail("a failed batch returned without draining the accepted copy");
        if (rc != 0) break;
        std::printf("expert cache fill failure: a failed batch left reused bytes intact%s\n",
                    fail_wait ? " after the device wait" : "");
    }
    cudaStreamDestroy(reuse);
    cudaFreeHost(source);
    if (rc == 0) std::puts("expert cache fill failure: accepted copies drain before reuse");
    return rc;
#endif
}
