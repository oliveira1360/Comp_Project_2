#ifndef COMPAR2627_SOFTMAX_V1_BASE_CUH
#define COMPAR2627_SOFTMAX_V1_BASE_CUH

// Softmax V1 (baseline): 1 thread per row, 3 passes over C channels.

#include <cmath>
#include <cuda_runtime.h>
#include "launch_config.h"

__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const float* x = inp + row * C;
        float* y = out + row * C;
        float maxv = x[0];
        for (int c = 1; c < C; c++) if (x[c] > maxv) maxv = x[c];
        float sum = 0.0f;
        for (int c = 0; c < C; c++) {
            const float e = expf(x[c] - maxv);
            y[c] = e;
            sum += e;
        }
        for (int c = 0; c < C; c++) y[c] /= sum;
    }
}

static inline void softmax_forward_v1(float* d_out, const float* d_inp,
                                      const int rows, const int C) {
    static const int max_block = occupancy_block_size(softmax_forward_kernel);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows, sm_count);
    const int grid = (rows + block - 1) / block;
    softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
}

#endif // COMPAR2627_SOFTMAX_V1_BASE_CUH
