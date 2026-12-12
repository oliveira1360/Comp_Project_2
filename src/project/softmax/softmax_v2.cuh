#ifndef COMPAR2627_SOFTMAX_V2_CUH
#define COMPAR2627_SOFTMAX_V2_CUH

// Softmax V2: 1 warp (32 threads) per row, coalesced stride-32 accesses,
// and register-only warp shuffle reductions for max and sum (single write to y).

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include "launch_config.h"

// Sum `val` across all 32 lanes via direct register-to-register swaps (5 steps: 16->8->4->2->1).
__device__ static __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        // Read partner lane's register (lane ^ offset) directly through the warp crossbar;
        // 0xffffffffu = all 32 lanes active, so every lane ends up with the full sum.
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Max across all 32 lanes (5 butterfly steps: 16 -> 8 -> 4 -> 2 -> 1).
__device__ static __forceinline__ float softmax_warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}


__global__ static void softmax_forward_kernel_v2(float* out, const float* inp,
                                                 int rows, int C)
{
    const int warps_per_block = blockDim.x / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps_per_block + warp_id;

    // Warp-uniform exit: all 32 lanes share `row`, keeping 0xffffffffu valid.
    if (row >= rows) return;

    const std::size_t row_off = static_cast<std::size_t>(row) * C;
    const float* x = inp + row_off;
    float* y = out + row_off;

    // Pass 1: row max (coalesced stride-32 + warp max).
    float max = -INFINITY;
    for (int c = lane; c < C; c += 32) {
        max = fmaxf(max, x[c]);
    }
    max = softmax_warp_reduce_max(max);

    // Pass 2: sum of exp(x[c] - max) (coalesced stride-32 + warp sum).
    float sum = 0.0f;
    for (int c = lane; c < C; c += 32) {
        sum += expf(x[c] - max);
    }
    const float inv_sum = 1.0f / warp_reduce_sum(sum);

    // Pass 3: single coalesced write to y[c].
    for (int c = lane; c < C; c += 32) {
        y[c] = expf(x[c] - max) * inv_sum;
    }
}

static inline void softmax_forward_v2(float* d_out, const float* d_inp,
                                      const int rows, const int C) {
    static const int max_block = occupancy_block_size(softmax_forward_kernel_v2);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows * kWarpSize, sm_count);
    const int warps_per_block = block / kWarpSize;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    softmax_forward_kernel_v2<<<grid, block>>>(d_out, d_inp, rows, C);
}


#endif // COMPAR2627_SOFTMAX_V2_CUH
