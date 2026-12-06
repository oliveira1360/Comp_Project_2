// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "project.h"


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

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
