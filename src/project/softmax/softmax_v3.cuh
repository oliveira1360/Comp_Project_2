#ifndef COMPAR2627_SOFTMAX_V3_CUH
#define COMPAR2627_SOFTMAX_V3_CUH

// Softmax V3: 1 warp per row + 128-bit float4 register caching (up to C=128).
// For C=128 (32 * 4), each lane does 1 float4 load, 4 expf() in registers, and 1 float4 store.

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include "launch_config.h"
#include "softmax_v2.cuh"

__global__ static void softmax_forward_kernel_v3(float* out, const float* inp,
                                                 int rows, int C) {
    const int warps_per_block = blockDim.x / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps_per_block + warp_id;

    // Warp-uniform exit so all 32 lanes stay active in __shfl_xor_sync.
    if (row >= rows) return;

    const int n4 = C / 4; // <= 32 float4s per row (at most 1 float4 per lane)
    const std::size_t row_off4 = static_cast<std::size_t>(row) * n4;
    const float4* x4 = reinterpret_cast<const float4*>(inp) + row_off4;
    float4* y4 = reinterpret_cast<float4*>(out) + row_off4;

    // Single 128-bit load into registers; inactive lanes (C < 128) hold -INFINITY.
    const bool active = (lane < n4);
    const float4 v = active
        ? x4[lane]
        : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

    // Row max directly from registers + warp butterfly max.
    const float local_max = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    const float row_max = softmax_warp_reduce_max(local_max);

    // Compute expf() once into registers + warp butterfly sum.
    const float4 e = active
        ? make_float4(expf(v.x - row_max), expf(v.y - row_max),
                      expf(v.z - row_max), expf(v.w - row_max))
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float inv_sum = 1.0f / warp_reduce_sum(e.x + e.y + e.z + e.w);

    // Single 128-bit store to global memory.
    if (active) {
        y4[lane] = make_float4(e.x * inv_sum, e.y * inv_sum, e.z * inv_sum, e.w * inv_sum);
    }
}

static inline void softmax_forward_v3(float* d_out, const float* d_inp,
                                      const int rows, const int C) {
    // Fast path requires C % 4 == 0, C <= 128 (1 float4/lane), and 16-byte alignment.
    const bool aligned16 = is_float4_aligned(d_inp) && is_float4_aligned(d_out);

    if (C % 4 != 0 || C > 128 || !aligned16) {
        softmax_forward_v2(d_out, d_inp, rows, C);
        return;
    }

    static const int max_block = occupancy_block_size(softmax_forward_kernel_v3);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows * kWarpSize, sm_count);
    const int warps_per_block = block / kWarpSize;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    softmax_forward_kernel_v3<<<grid, block>>>(d_out, d_inp, rows, C);
}

#endif // COMPAR2627_SOFTMAX_V3_CUH
