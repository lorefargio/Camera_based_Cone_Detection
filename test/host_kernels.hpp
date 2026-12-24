// Compiles src/cuda_kernels.cu for the CPU: one thread per block, so shared memory is private to it.
#pragma once

#include <opencv2/core.hpp>

#include <cmath>
#include <cstdint>

namespace host {

struct Index { int x, y; };
static Index blockIdx, threadIdx{0, 0}, blockDim{1, 1};
inline void __syncthreads() {}

#define HOST_KERNEL_TEST
#define __global__ static
#define __shared__
#include "../src/cuda_kernels.cu"
#undef __global__
#undef __shared__

template <typename Kernel>
void forEachBlock(int w, int h, Kernel kernel) {
    for (blockIdx.y = 0; blockIdx.y < h; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < w; ++blockIdx.x) kernel();
}

} // namespace host
