#ifndef COMPAR2627_PIPELINE_COMMON_H
#define COMPAR2627_PIPELINE_COMMON_H

// Shared model dimensions, parameter container, memory helpers, and
// entry points for all GPU pipeline versions under src/assemble/block_forward/.

#include <cstddef>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "project.h"

#ifdef CHECK
#include <iostream>

#define PIPELINE_CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error " << __FILE__ << ":" << __LINE__ \
                  << ": status " << static_cast<int>(st) << std::endl; \
        std::exit(1); \
    } \
} while (0)
#else
#define PIPELINE_CUBLAS_CHECK(call) (call)
#endif

// Reference transformer block dimensions (Section 3.2 of the assignment).
static constexpr int B = 8;
static constexpr int T = 128;
static constexpr int C = 256;
static constexpr int NH = 4;
static constexpr int HS = C / NH;
static constexpr int FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes executed after one untimed warm-up pass.
static constexpr int GPU_REPS = 10;

// Input tensor and read-only weights shared by host (CPU) and device (GPU) paths.
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};

// Allocate n floats on the host (pageable RAM).
static inline float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// Allocate n uninitialized floats in GPU global memory (VRAM).
static inline float *device_alloc(std::size_t n) {
    float *d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

// Allocate n floats on the GPU and synchronously copy host data `h` into it.
static inline float *to_device(const float *h, std::size_t n) {
    float *d = device_alloc(n);
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

// Copy all input and weight arrays from host `h` to newly allocated device buffers.
static inline Params copy_params_to_device(const Params &h) {
    Params d{
        to_device(h.x, ROWS * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, 3 * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, FFN * C),
        to_device(h.ffn2_w, C * FFN)
    };
    return d;
}

// Release all device buffers belonging to a GPU Params struct.
static inline void free_device_params(const Params &d) {
    float *all[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

// Pipeline version entry points. Each copies inputs/weights to the GPU, runs one
// untimed warm-up pass, times GPU_REPS forward passes with cudaEvents, and
// copies the final [ROWS, C] output back to host `out`.
void run_gpu_v0_base(int version, const Params &h, float *out);
void run_gpu_v1_async_copy(int version, const Params &h, float *out);
void run_gpu_v2_qkv_streams(int version, const Params &h, float *out);
void run_gpu_v3_fused(int version, const Params &h, float *out);
void run_gpu_v4_mem_reuse(int version, const Params &h, float *out);
void run_gpu_v5_strided_qkv(int version, const Params &h, float *out);
void run_gpu_v6_cuda_graph(int version, const Params &h, float *out);
void run_gpu_v7_batch_streams(int version, const Params &h, float *out);

#endif // COMPAR2627_PIPELINE_COMMON_H
