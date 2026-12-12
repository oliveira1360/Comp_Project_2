#ifndef COMPAR2627_RESIDUAL_V1_BASE_CUH
#define COMPAR2627_RESIDUAL_V1_BASE_CUH

// Residual V1 (baseline): 1 thread per element (scalar float addition).

#include <cuda_runtime.h>
#include "launch_config.h"

__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = a[idx] + b[idx];
    }
}

static inline void residual_forward_v1(float* d_out, const float* d_a,
                                       const float* d_b, const int N,
                                       cudaStream_t stream) {
    static const int max_block = occupancy_block_size(residual_forward_kernel);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, N, sm_count);
    const int grid = (N + block - 1) / block;
    residual_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
}

#endif // COMPAR2627_RESIDUAL_V1_BASE_CUH
