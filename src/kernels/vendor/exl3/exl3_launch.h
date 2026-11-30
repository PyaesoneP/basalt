// src/kernels/vendor/exl3/exl3_launch.h - the vendored EXL3 kernels' one spelling of a kernel launch.
//
// basalt_exl3_launch(kernel, grid, block, shared, stream, args...) is kernel<<<grid, block, shared, stream>>>(args...),
// with an opt-in cudaGetLastError after every launch (BASALT_EXL3_LAUNCH_CHECK=1) that names the launch that failed.
// This is the engine's launch macro with the vendor drop's HIP and Metal branches dropped: Basalt is CUDA-only.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

template <class... KA, class... CA>
inline void basalt_exl3_launch_at(const char* file, int line, void (*kernel)(KA...), dim3 grid, dim3 block, size_t shared,
                                  cudaStream_t stream, CA&&... args) {
    kernel<<<grid, block, shared, stream>>>(static_cast<KA>(args)...);
    static const bool check = std::getenv("BASALT_EXL3_LAUNCH_CHECK") != nullptr;   // report the launch that failed (not a later call)
    if (check) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            std::fprintf(stderr, "exl3 launch failed at %s:%d: %s (grid %u,%u,%u block %u,%u,%u shared %zu)\n", file, line,
                         cudaGetErrorString(e), grid.x, grid.y, grid.z, block.x, block.y, block.z, shared);
    }
}
#define basalt_exl3_launch(...) basalt_exl3_launch_at(__FILE__, __LINE__, __VA_ARGS__)
