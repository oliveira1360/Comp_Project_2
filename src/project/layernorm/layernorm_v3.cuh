#ifndef COMPAR2627_LAYERNORM_V3_CUH
#define COMPAR2627_LAYERNORM_V3_CUH

// LayerNorm V3: 1 warp per row + 128-bit float4 loads/stores + register caching.
// Reads `x` from global memory only once (2 float4/lane for C=256) and keeps it in registers.

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include "launch_config.h"
#include "layernorm_v2.cuh"

constexpr int LN_V3_MAX_VEC = 2; // 2 float4/lane * 32 lanes * 4 floats = up to C=256 channels

__global__ static void layernorm_forward_kernel_v3(float* out, const float* inp,
                                                   const float* __restrict__ weight,
                                                   const float* __restrict__ bias,
                                                   int rows, int C, float eps) {
    const int warps_per_block = blockDim.x / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps_per_block + warp_id;

    // Warp-uniform exit so all 32 lanes stay active in warp_reduce_sum.
    if (row >= rows) return;

    const int n4 = C / 4; // number of float4 elements per row (caller ensures C % 4 == 0)
    const std::size_t row_off4 = static_cast<std::size_t>(row) * n4;
    const float4* x4 = reinterpret_cast<const float4*>(inp) + row_off4;
    float4* y4 = reinterpret_cast<float4*>(out) + row_off4;
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float inv_C = 1.0f / static_cast<float>(C);

    // Pass 1: load x once via 128-bit float4 loads and cache in private registers.
    // #pragma unroll keeps vals[0]/vals[1] indexed by constants (zero Local Memory spill).
    float4 vals[LN_V3_MAX_VEC];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < LN_V3_MAX_VEC; k++) {
        const int idx4 = lane + k * 32;
        if (idx4 < n4) {
            const float4 v = x4[idx4];
            vals[k] = v;
            sum += v.x + v.y + v.z + v.w;
        }
    }
    const float mean = warp_reduce_sum(sum) * inv_C;

    // Pass 2: compute variance directly from registers (zero global/L2 loads).
    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < LN_V3_MAX_VEC; k++) {
        if (lane + k * 32 < n4) {
            const float4 v = vals[k];
            const float dx = v.x - mean;
            const float dy = v.y - mean;
            const float dz = v.z - mean;
            const float dw = v.w - mean;
            var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
        }
    }
    const float rstd = rsqrtf(warp_reduce_sum(var_sum) * inv_C + eps);

    // Pass 3: normalize from registers, load w/b and write y via 128-bit float4 ops.
    #pragma unroll
    for (int k = 0; k < LN_V3_MAX_VEC; k++) {
        const int idx4 = lane + k * 32;
        if (idx4 < n4) {
            const float4 v = vals[k];
            const float4 w = w4[idx4];
            const float4 b = b4[idx4];
            y4[idx4] = make_float4(
                (v.x - mean) * rstd * w.x + b.x,
                (v.y - mean) * rstd * w.y + b.y,
                (v.z - mean) * rstd * w.z + b.z,
                (v.w - mean) * rstd * w.w + b.w);
        }
    }
}

static inline void layernorm_forward_v3(float* d_out, const float* d_inp,
                                        const float* d_weight, const float* d_bias,
                                        const int rows, const int C, const float eps,
                                        cudaStream_t stream) {
    // Fast path requires C % 4 == 0, C <= 256 (fits in 2 float4/lane), and 16-byte alignment.
    const bool aligned16 =
        is_float4_aligned(d_inp) && is_float4_aligned(d_out) &&
        is_float4_aligned(d_weight) && is_float4_aligned(d_bias);

    if (C % 4 != 0 || C > LN_V3_MAX_VEC * 32 * 4 || !aligned16) {
        layernorm_forward_v2(d_out, d_inp, d_weight, d_bias, rows, C, eps, stream);
        return;
    }

    static const int max_block = occupancy_block_size(layernorm_forward_kernel_v3);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows * kWarpSize, sm_count);
    const int warps_per_block = block / kWarpSize;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    layernorm_forward_kernel_v3<<<grid, block, 0, stream>>>(
        d_out, d_inp, d_weight, d_bias, rows, C, eps);
}

#endif // COMPAR2627_LAYERNORM_V3_CUH
