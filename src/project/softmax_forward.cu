// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "softmax/softmax_v1_base.cuh"
#include "softmax/softmax_v2.cuh"
#include "softmax/softmax_v3.cuh"
#include "softmax/softmax_v4.cuh"

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    if (rows < 0 || C < 0) {
        std::cerr << "softmax_forward: rows and C must not be negative (got rows="
                  << rows << ", C=" << C << ")" << std::endl;
        std::exit(1);
    }
    if (rows == 0 || C == 0) return;

    switch (version) {
        case 1: {
            softmax_forward_v1(d_out, d_inp, rows, C);
            break;
        }
        case 2: {
            softmax_forward_v2(d_out, d_inp, rows, C);
            break;
        }
        case 3: {
            softmax_forward_v3(d_out, d_inp, rows, C);
            break;
        }
        case 4: {
            softmax_forward_v4(d_out, d_inp, rows, C);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
