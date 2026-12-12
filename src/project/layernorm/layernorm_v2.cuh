#ifndef COMPAR2627_LAYERNORM_V2_CUH
#define COMPAR2627_LAYERNORM_V2_CUH

// LayerNorm V2: 1 warp (32 threads) per row, coalesced stride-32 accesses,
// and register-only warp shuffle reductions (no shared memory, no __syncthreads).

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

__global__ static void layernorm_forward_kernel_v2(float* out, const float* inp,
                                                   const float* weight, const float* bias,
                                                   int rows, int C, float eps) {
    const int warps_per_block = blockDim.x / 32;
    const int warp_id = threadIdx.x / 32; // warp index inside the block
    const int lane = threadIdx.x % 32;    // lane index inside the warp (0..31)
    const int row = blockIdx.x * warps_per_block + warp_id;

    // Warp-uniform exit: all 32 lanes share `row`, keeping the 0xffffffffu shuffle mask valid.
    if (row >= rows) return;

    const std::size_t row_off = static_cast<std::size_t>(row) * C;
    const float* x = inp + row_off;
    float* y = out + row_off;
    const float inv_C = 1.0f / static_cast<float>(C);

    // Pass 1: each lane sums C/32 elements in a private register (coalesced stride-32 loads).
    float sum = 0.0f;
    for (int c = lane; c < C; c += 32) {
        sum += x[c];
    }
    // Combine all 32 partial register sums and divide once by C (exact for any C).
    const float mean = warp_reduce_sum(sum) * inv_C;

    // Pass 2: same coalesced pattern + warp reduction for variance (x stays hot in L2).
    float var_sum = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float d = x[c] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(warp_reduce_sum(var_sum) * inv_C + eps);

    // Pass 3: normalize and write y[c] with coalesced stride-32 stores.
    for (int c = lane; c < C; c += 32) {
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
    }
}

static inline void layernorm_forward_v2(float* d_out, const float* d_inp,
                                        const float* d_weight, const float* d_bias,
                                        const int rows, const int C, const float eps,
                                        cudaStream_t stream) {
    static const int max_block = occupancy_block_size(layernorm_forward_kernel_v2);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows * kWarpSize, sm_count);
    const int warps_per_block = block / kWarpSize;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    layernorm_forward_kernel_v2<<<grid, block, 0, stream>>>(
        d_out, d_inp, d_weight, d_bias, rows, C, eps);
}

#endif // COMPAR2627_LAYERNORM_V2_CUH

