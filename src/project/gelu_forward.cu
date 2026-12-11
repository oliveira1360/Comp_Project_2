
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "launch_config.h"

__device__ static float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}


__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out[i] = gelu(inp[i]);
}


__global__ static void gelu_forward_kernel_v2(float* out, const float* inp, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // index in float4 units
    const int n4 = N / 4;                                  // number of complete float4s

    if (i < n4) {
        const float4 x = reinterpret_cast<const float4*>(inp)[i];   // one 16-byte load
        float4 y;
        y.x = gelu(x.x);
        y.y = gelu(x.y);
        y.z = gelu(x.z);
        y.w = gelu(x.w);
        reinterpret_cast<float4*>(out)[i] = y;                      // one 16-byte store
    }

    // Tail: the last N % 4 elements do not fill a float4; the first threads handle them one by one.
    const int tail = n4 * 4 + i;
    if (i < N % 4) out[tail] = gelu(inp[tail]);
}


void gelu_forward(const int version, float* d_out, const float* d_inp,
                  const int N, cudaStream_t stream) {
    if (N < 0) {
        std::cerr << "gelu_forward: N must not be negative (got " << N << ")" << std::endl;
        std::exit(1);
    }
    if (N == 0) return;  // nothing to compute; a grid of 0 blocks is an invalid launch

    switch (version) {
        case 1: {
            // Block size chosen once by the occupancy API (see launch_config.h).
            static const int block = occupancy_block_size(gelu_forward_kernel);
            const int grid = (N + block - 1) / block;
            gelu_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            break;
        }
        case 2: {
            if (!is_float4_aligned(d_inp) || !is_float4_aligned(d_out)) {
                std::cerr << "gelu_forward v2: input and output must be 16-byte aligned (float4 accesses)" << std::endl;
                std::exit(1);
            }
            static const int block = occupancy_block_size(gelu_forward_kernel_v2);
            const int threads = (N + 3) / 4;                   // one thread per float4 (rounded up)
            const int grid = (threads + block - 1) / block;
            gelu_forward_kernel_v2<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    gelu_forward(version, d_out, d_inp, N, nullptr);
}


