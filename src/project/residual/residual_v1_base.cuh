#ifndef COMPAR2627_RESIDUAL_V1_BASE_CUH
#define COMPAR2627_RESIDUAL_V1_BASE_CUH

// Residual V1 (baseline): 1 thread per element (scalar float addition).

#include <cuda_runtime.h>

__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = a[idx] + b[idx];
    }
}

static inline void residual_forward_v1(float* d_out, const float* d_a,
                                       const float* d_b, const int N,
                                       cudaStream_t stream) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;
    residual_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
}

#endif // COMPAR2627_RESIDUAL_V1_BASE_CUH
