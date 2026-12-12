// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "layernorm/layernorm_v1_base.cuh"
#include "layernorm/layernorm_v2.cuh"
#include "layernorm/layernorm_v3.cuh"
#include "layernorm/layernorm_v4.cuh"


void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps,
                        cudaStream_t stream) {
    if (rows < 0 || C < 0) {
        std::cerr << "layernorm_forward: rows and C must not be negative (got rows="
                  << rows << ", C=" << C << ")" << std::endl;
        std::exit(1);
    }
    if (rows == 0 || C == 0) return;

    switch (version) {
        case 1: {
            layernorm_forward_v1(d_out, d_inp, d_weight, d_bias, rows, C, eps, stream);
            break;
        }
        case 2: {
            layernorm_forward_v2(d_out, d_inp, d_weight, d_bias, rows, C, eps, stream);
            break;
        }
        case 3: {
            layernorm_forward_v3(d_out, d_inp, d_weight, d_bias, rows, C, eps, stream);
            break;
        }
        case 4: {
            layernorm_forward_v4(d_out, d_inp, d_weight, d_bias, rows, C, eps, stream);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    layernorm_forward(version, d_out, d_inp, d_weight, d_bias, rows, C, eps, nullptr);
}

