// Pipeline V0 (Baseline): original strictly sequential execution on the
// default CUDA stream (Stream 0).
//
// Execution flow on Stream 0:
//   LN1 -> QKV GEMM (3*C) -> 3x synchronous D2D cudaMemcpy2D (Q, K, V)
//       -> Attention -> Output Proj -> Residual 1
//       -> LN2 -> FFN1 -> GELU -> FFN2 -> Residual 2
//
// Kept unmodified in behavior as the GPU performance baseline for Phase 2.

#include <cstdio>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

// Dedicated intermediate device buffers (13 buffers, ~21 MB total).
struct GpuBuffersV0 {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};

static GpuBuffersV0 make_gpu_buffers_v0() {
    GpuBuffersV0 b{
        device_alloc(ROWS * C),      // ln1_out
        device_alloc(ROWS * 3 * C),  // qkv (concatenated [Q | K | V] per row)
        device_alloc(ROWS * C),      // q
        device_alloc(ROWS * C),      // k
        device_alloc(ROWS * C),      // v
        device_alloc(ROWS * C),      // attn_out
        device_alloc(ROWS * C),      // attn_proj_out
        device_alloc(ROWS * C),      // resid1
        device_alloc(ROWS * C),      // ln2_out
        device_alloc(ROWS * FFN),    // ffn1_out
        device_alloc(ROWS * FFN),    // gelu_out
        device_alloc(ROWS * C),      // ffn2_out
        device_alloc(ROWS * C)       // resid2 (final block output)
    };
    return b;
}

static void free_gpu_buffers_v0(const GpuBuffersV0 &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

// Enqueues one full transformer block forward pass on Stream 0.
// Does not synchronize: callers must synchronize before reading b.resid2.
static void gpu_forward_v0(int version, AttentionKernel attention, cublasHandle_t cublas,
                           const Params &d, const GpuBuffersV0 &b) {
    // 1. Pre-attention LayerNorm and fused QKV linear projection [ROWS, 3*C].
    layernorm_forward(version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    // 2. Split [ROWS, 3*C] into three contiguous [ROWS, C] buffers on Stream 0.
    //    These three D2D copies are independent, but run sequentially here.
    CUDA_CHECK(cudaMemcpy2D(b.q, C * sizeof(float), b.qkv + 0 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.k, C * sizeof(float), b.qkv + 1 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.v, C * sizeof(float), b.qkv + 2 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));

    // 3. Causal multi-head self-attention, output projection, and residual add.
    attention_forward(static_cast<int>(attention), b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(cublas, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    residual_forward(residual_version_for(version), b.resid1, d.x, b.attn_proj_out, ROWS * C);

    // 4. Pre-FFN LayerNorm, feed-forward network (expand -> GELU -> contract), and residual add.
    layernorm_forward(version, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(gelu_version_for(version), b.gelu_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(cublas, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(residual_version_for(version), b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

} // namespace

void run_gpu_v0_base(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights to VRAM, allocate buffers, init cuBLAS.
    Params d = copy_params_to_device(h);
    GpuBuffersV0 b = make_gpu_buffers_v0();

    cublasHandle_t cublas;
    PIPELINE_CUBLAS_CHECK(cublasCreate(&cublas));

    // Untimed warm-up pass (absorbs one-off CUDA/cuBLAS initialization costs).
    gpu_forward_v0(version, attention, cublas, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: GPU_REPS consecutive forward passes measured on Stream 0.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, STREAM_ZERO));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward_v0(version, attention, cublas, d, b);
    CUDA_CHECK(cudaEventRecord(stop, STREAM_ZERO));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v0-base): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Copy final result back to host for CPU reference validation.
    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up GPU resources.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(cublas));
    free_gpu_buffers_v0(b);
    free_device_params(d);
}
