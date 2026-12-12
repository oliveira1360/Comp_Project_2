
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "residual/residual_v1_base.cuh"
#include "residual/residual_v2.cuh"

void residual_forward(const int version, float* d_out, const float* d_a,
                      const float* d_b, const int N, cudaStream_t stream) {
    if (N < 0) {
        std::cerr << "residual_forward: N must not be negative (got " << N << ")" << std::endl;
        std::exit(1);
    }
    if (N == 0) return;

    switch (version) {
        case 1:
            residual_forward_v1(d_out, d_a, d_b, N, stream);
            break;
        case 2:
            residual_forward_v2(d_out, d_a, d_b, N, stream);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    residual_forward(version, d_out, d_a, d_b, N, nullptr);
}
