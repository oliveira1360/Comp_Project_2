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
// The timed window must be long enough for the GPU to leave its idle clock
// state: the CPU reference runs before each test and the GPU drops to ~500 MHz
// meanwhile. With 10 passes (~7 ms with attention V2) the window ended before
// the clocks ramped up and the results varied by up to 10x between runs.
static constexpr int GPU_REPS = 200;

// Named CUDA stream and flag constants to avoid magic `0` literals in API calls.
static constexpr cudaStream_t STREAM_ZERO = nullptr;
static constexpr unsigned int DEFAULT_CUDA_FLAGS = 0u;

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

/**
 * Attention kernel used by a pipeline. The other kernels keep using the
 * integer `version` argument of run_gpu_*; attention is selected separately
 * because only attention has an optimized (V2) implementation that the
 * strided pipelines (V5-V7) can call directly on the interleaved QKV buffer.
 */
enum class AttentionKernel : int {
    Naive = 1,  // one thread per query, scores in local memory (attention V1)
    Tiled = 2,  // shared-memory K/V tiles, one warp per query (attention V2)
};

// Stream-aware overloads of src/project/* launchers (defined alongside their
// original Stream 0 signatures without altering include/project.h).
void gelu_forward(int version, float *d_out, const float *d_inp, int N, cudaStream_t stream);
void residual_forward(int version, float *d_out, const float *d_a, const float *d_b,
                      int N, cudaStream_t stream);
void layernorm_forward(int version, float *d_out, const float *d_inp,
                       const float *d_weight, const float *d_bias,
                       int rows, int C, float eps, cudaStream_t stream);

// Cap pipeline kernel_version to ops that only implement V1/V2 (so -k 3 selects
// LayerNorm V3 while GELU and Residual use their V2 float4 kernels).
static inline int gelu_version_for(int version) { return (version >= 2) ? 2 : 1; }
static inline int residual_version_for(int version) { return (version >= 2) ? 2 : 1; }

// Per-op kernel version configuration for pipeline runs and isolated ablation benchmarks.
struct KernelConfig {
    int layernorm = 1;  // 1..4
    int gelu = 1;       // 1..2
    int residual = 1;   // 1..2
    AttentionKernel attention = AttentionKernel::Naive; // 1=Naive, 2=Tiled

    static KernelConfig from_version(int version, AttentionKernel attn) {
        return KernelConfig{
            version,
            gelu_version_for(version),
            residual_version_for(version),
            attn
        };
    }
};

// Shared pipeline-specific kernels (defined once in pipeline_kernels.cu).
void fused_residual_layernorm_forward(float *resid_out, float *ln_out,
                                      const float *a, const float *b,
                                      const float *weight, const float *bias,
                                      int rows, int channels, float eps,
                                      cudaStream_t stream);
void attention_strided_qkv_naive_forward(float *out, const float *qkv,
                                         int batch, int seq_len,
                                         int num_heads, int head_size,
                                         cudaStream_t stream);

// Pipeline version entry points. Each copies inputs/weights to the GPU, runs one
// untimed warm-up pass, times GPU_REPS forward passes with cudaEvents, and
// copies the final [ROWS, C] output back to host `out`.
void run_gpu_v0_base(const KernelConfig &cfg, const Params &h, float *out);
void run_gpu_v1_async_copy(const KernelConfig &cfg, const Params &h, float *out);
void run_gpu_v2_qkv_streams(const KernelConfig &cfg, const Params &h, float *out);
void run_gpu_v3_fused(const KernelConfig &cfg, const Params &h, float *out);
void run_gpu_v4_mem_reuse(const KernelConfig &cfg, const Params &h, float *out);
void run_gpu_v5_strided_qkv(const KernelConfig &cfg, const Params &h, float *out);
void run_gpu_v6_cuda_graph(const KernelConfig &cfg, const Params &h, float *out);
void run_gpu_v7_batch_streams(const KernelConfig &cfg, const Params &h, float *out);

// Backwards-compatible overloads preserving (int version, AttentionKernel) callers.
static inline void run_gpu_v0_base(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v0_base(KernelConfig::from_version(version, attention), h, out);
}
static inline void run_gpu_v1_async_copy(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v1_async_copy(KernelConfig::from_version(version, attention), h, out);
}
static inline void run_gpu_v2_qkv_streams(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v2_qkv_streams(KernelConfig::from_version(version, attention), h, out);
}
static inline void run_gpu_v3_fused(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v3_fused(KernelConfig::from_version(version, attention), h, out);
}
static inline void run_gpu_v4_mem_reuse(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v4_mem_reuse(KernelConfig::from_version(version, attention), h, out);
}
static inline void run_gpu_v5_strided_qkv(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v5_strided_qkv(KernelConfig::from_version(version, attention), h, out);
}
static inline void run_gpu_v6_cuda_graph(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v6_cuda_graph(KernelConfig::from_version(version, attention), h, out);
}
static inline void run_gpu_v7_batch_streams(int version, AttentionKernel attention, const Params &h, float *out) {
    run_gpu_v7_batch_streams(KernelConfig::from_version(version, attention), h, out);
}

#endif // COMPAR2627_PIPELINE_COMMON_H
