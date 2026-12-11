#ifndef COMPAR2627_TRANSFORMER_CUDA_H
#define COMPAR2627_TRANSFORMER_CUDA_H

#ifdef CHECK
#include <cstdlib>
#include <iostream>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__ << ": " \
                  << cudaGetErrorString(err) << std::endl; \
        std::exit(1); \
    } \
} while (0)
#else
#define CUDA_CHECK(call) (call)
#endif

// Returns 1 (pass) if the max abs diff between actual/expected is within
// tol, else 0 (fail). Always prints a one-line summary -- use this from
// every kernel test harness so output format is consistent across the
// project.
int check_tensor(const float* actual, const float* expected, int n,
                                float tol, const char* name);


// Host launcher functions for each op's CUDA project. Each .cu file in
// this directory defines its own __global__ project (kernel1 = naive,
// given; kernel2 = TODO, yours) plus one of these launcher functions
// that dispatches on `version`. All pointers are device pointers.
//
// Build each file standalone (with its own main() test harness) via
// `make tests` (adds -DSTANDALONE_TEST), or link them together without
// a main() into the assembled pipeline via `make assemble` -- see the
// Makefile and assemble/block_forward.cu.

void gelu_forward(int version, float* d_out, const float* d_inp, int N);

void residual_forward(int version, float* d_out, const float* d_a, const float* d_b, int N);

void layernorm_forward(int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        int rows, int C, float eps);

void softmax_forward(int version, float* d_out, const float* d_inp, int rows, int C);

// q, k, v, d_out: device pointers, layout [B, T, NH, HS] contiguous
// (== [B, T, C] with C = NH*HS). Version 1 needs T <= MAX_T in
// attention_forward.cu (bump it there if you need a longer sequence);
// version 2 has no limit on T. Any dimension equal to 0 is a no-op.
void attention_forward(int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, int B, int T, int NH, int HS);

typedef struct CUstream_st* cudaStream_t;  // same typedef as cuda_runtime.h (no CUDA include needed here)

// Attention V2 (shared-memory tiling) with explicit row stride and stream.
// ld = row stride of q/k/v in floats: NH*HS for separate [B, T, C] buffers,
// 3*NH*HS when q/k/v point into one interleaved [B, T, 3C] QKV buffer.
// d_out is always contiguous [B, T, C]. Usable inside CUDA Graph capture.
void attention_forward_v2(float* d_out, const float* d_q, const float* d_k, const float* d_v,
                          int B, int T, int NH, int HS, int ld, cudaStream_t stream);

#endif //COMPAR2627_TRANSFORMER_CUDA_H
