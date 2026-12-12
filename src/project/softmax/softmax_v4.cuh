#ifndef COMPAR2627_SOFTMAX_V4_CUH
#define COMPAR2627_SOFTMAX_V4_CUH

// Softmax V4: V3 (float4 + register caching) + fast SFU hardware intrinsics (__expf, __fdividef).

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include "launch_config.h"
#include "softmax_v2.cuh"

__global__ static void softmax_forward_kernel_v4(float* out, const float* inp,
                                                 int rows, int C) {
    const int warps_per_block = blockDim.x / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps_per_block + warp_id;

    if (row >= rows) return;

    const int n4 = C / 4;
    const std::size_t row_off4 = static_cast<std::size_t>(row) * n4;
    const float4* x4 = reinterpret_cast<const float4*>(inp) + row_off4;
    float4* y4 = reinterpret_cast<float4*>(out) + row_off4;

    const bool active = (lane < n4);
    const float4 v = active
        ? x4[lane]
        : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

    const float local_max = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    const float row_max = softmax_warp_reduce_max(local_max);

    // Hardware SFU fast exponential (MUFU.EX2) and fast reciprocal (MUFU.RCP).
    const float4 e = active
        ? make_float4(__expf(v.x - row_max), __expf(v.y - row_max),
                      __expf(v.z - row_max), __expf(v.w - row_max))
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float inv_sum = __fdividef(1.0f, warp_reduce_sum(e.x + e.y + e.z + e.w));

    if (active) {
        y4[lane] = make_float4(e.x * inv_sum, e.y * inv_sum, e.z * inv_sum, e.w * inv_sum);
    }
}

static inline void softmax_forward_v4(float* d_out, const float* d_inp,
                                      const int rows, const int C) {
    const bool aligned16 = is_float4_aligned(d_inp) && is_float4_aligned(d_out);

    if (C % 4 != 0 || C > 128 || !aligned16) {
        softmax_forward_v2(d_out, d_inp, rows, C);
        return;
    }

    static const int max_block = occupancy_block_size(softmax_forward_kernel_v4);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows * kWarpSize, sm_count);
    const int warps_per_block = block / kWarpSize;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    softmax_forward_kernel_v4<<<grid, block>>>(d_out, d_inp, rows, C);
}

#endif // COMPAR2627_SOFTMAX_V4_CUH
