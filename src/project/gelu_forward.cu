
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "launch_config.h"

/** GELU with GPT-2's tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))). */
__device__ static float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}


/** V1: one thread per element. */
__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    const int element = blockIdx.x * blockDim.x + threadIdx.x;
    if (element >= N) return;
    out[element] = gelu(inp[element]);
}


/**
 * V2: one float4 (four consecutive elements) per thread, read and written with
 * a single 16-byte load and store. Needs 16-byte aligned `inp` and `out`.
 */
__global__ static void gelu_forward_kernel_v2(float* out, const float* inp, int N) {
    const int float4_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int float4_count = N / 4;                        // complete float4s in the input

    if (float4_index < float4_count) {
        const float4 in4 = reinterpret_cast<const float4*>(inp)[float4_index];
        float4 out4;
        out4.x = gelu(in4.x);
        out4.y = gelu(in4.y);
        out4.z = gelu(in4.z);
        out4.w = gelu(in4.w);
        reinterpret_cast<float4*>(out)[float4_index] = out4;
    }

    // Tail: the last N % 4 elements do not fill a float4; the first threads handle them one by one.
    const int tail_element = float4_count * 4 + float4_index;
    if (float4_index < N % 4) out[tail_element] = gelu(inp[tail_element]);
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
            const int thread_count = (N + 3) / 4;              // one thread per float4 (rounded up)
            const int grid = (thread_count + block - 1) / block;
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


