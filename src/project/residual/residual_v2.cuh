#ifndef COMPAR2627_RESIDUAL_V2_CUH
#define COMPAR2627_RESIDUAL_V2_CUH

// Residual V2: 128-bit float4 vectorized addition (4 floats/thread) + scalar tail
// + occupancy-chosen block size (fallback to V1 if pointers are not 16-byte aligned).

#include <cuda_runtime.h>
#include "launch_config.h"
#include "residual_v1_base.cuh"

__global__ static void residual_forward_kernel_v2(float* out, const float* a,
                                                  const float* b, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = N / 4;

    if (i < n4) {
        const float4 va = reinterpret_cast<const float4*>(a)[i];
        const float4 vb = reinterpret_cast<const float4*>(b)[i];
        reinterpret_cast<float4*>(out)[i] = make_float4(
            va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }

    // Scalar tail for the last N % 4 elements (handled by the first N % 4 threads).
    const int tail = n4 * 4 + i;
    if (i < N % 4) {
        out[tail] = a[tail] + b[tail];
    }
}

static inline void residual_forward_v2(float* d_out, const float* d_a,
                                       const float* d_b, const int N,
                                       cudaStream_t stream) {
    if (N <= 0) return;

    const bool aligned16 =
        is_float4_aligned(d_out) && is_float4_aligned(d_a) && is_float4_aligned(d_b);

    if (!aligned16) {
        residual_forward_v1(d_out, d_a, d_b, N, stream);
        return;
    }

    static const int max_block = occupancy_block_size(residual_forward_kernel_v2);
    static const int sm_count = device_sm_count();
    const int threads = (N + 3) / 4;
    const int block = block_size_for_grid(max_block, threads, sm_count);
    const int grid = (threads + block - 1) / block;
    residual_forward_kernel_v2<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
}

#endif // COMPAR2627_RESIDUAL_V2_CUH
