// src/kernels/vendor/exl3/exl3_launch.h - the vendored EXL3 kernels' one spelling of a kernel launch.
//
// basalt_exl3_launch(kernel, grid, block, shared, stream, args...) is kernel<<<grid, block, shared, stream>>>(args...).
// This is the engine's launch macro with the vendor drop's HIP and Metal branches dropped: Basalt is CUDA-only.
#pragma once

#include <cuda_runtime.h>

template <class... KA, class... CA>
inline void basalt_exl3_launch(void (*kernel)(KA...), dim3 grid, dim3 block, size_t shared, cudaStream_t stream,
                               CA&&... args) {
    kernel<<<grid, block, shared, stream>>>(static_cast<KA>(args)...);
}
