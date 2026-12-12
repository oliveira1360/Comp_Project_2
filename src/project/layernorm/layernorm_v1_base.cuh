#ifndef COMPAR2627_LAYERNORM_V1_BASE_CUH
#define COMPAR2627_LAYERNORM_V1_BASE_CUH

// LayerNorm V1 (baseline): 1 thread per row, 3 passes over C channels.

#include <cmath>
#include <cuda_runtime.h>
#include "launch_config.h"

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                                const float* weight, const float* bias,
                                                int rows, int C, float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
    {
        const float* x = inp + row * C;
        float* y = out + row * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += x[c];
        mean /= static_cast<float>(C);
        float var = 0.0f;
        for (int c = 0; c < C; c++) {
            float d = x[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(C);
        float rstd = 1.0f / sqrtf(var + eps);
        for (int c = 0; c < C; c++) {
            y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

static inline void layernorm_forward_v1(float* d_out, const float* d_inp,
                                        const float* d_weight, const float* d_bias,
                                        const int rows, const int C, const float eps,
                                        cudaStream_t stream) {
    static const int max_block = occupancy_block_size(layernorm_forward_kernel);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows, sm_count);
    const int grid = (rows + block - 1) / block;
    layernorm_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
}

#endif // COMPAR2627_LAYERNORM_V1_BASE_CUH
