// Pipeline V5 (Single Large QKV GEMM + Strided Attention — Zero Copies):
// implements the alternative QKV strategy suggested in README.md:
//
//   Instead of splitting QKV into 3 smaller GEMMs (V2/V3/V4) or paying for
//   3 D2D cudaMemcpy2D calls (V0/V1), V5 keeps ONE large cuBLAS GEMM
//   ([ROWS, C] @ [3*C, C]^T -> b.qkv [ROWS, 3*C]) and reads Q, K, V directly
//   from the interleaved rows of b.qkv with stride 3*C inside attention.
//
// Combined with V4's ping-pong buffers, fused Res1+LN2, and in-place GELU V2:
//   - Only 5 intermediate buffers (~10 MB total; no b.q, b.k, b.v, or b.gelu_out)
//   - Zero cudaMemcpy2D calls
//   - Only 9 GPU launches per forward pass (down from 14 in V0)

#include <cstdio>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

// 5 intermediate device buffers (~10 MB total).
struct GpuBuffersV5 {
    float *tmp_a;    // [ROWS, C]   (1 MB) ping-pong scratch + final output
    float *tmp_b;    // [ROWS, C]   (1 MB) ping-pong scratch
    float *qkv;      // [ROWS, 3*C] (3 MB) interleaved [Q | K | V] per row
    float *resid1;   // [ROWS, C]   (1 MB) kept alive from Res1 until Res2
    float *ffn_buf;  // [ROWS, FFN] (4 MB) shared by FFN1 and in-place GELU
};

static GpuBuffersV5 make_gpu_buffers_v5() {
    GpuBuffersV5 b{
        device_alloc(ROWS * C),      // tmp_a
        device_alloc(ROWS * C),      // tmp_b
        device_alloc(ROWS * 3 * C),  // qkv
        device_alloc(ROWS * C),      // resid1
        device_alloc(ROWS * FFN)     // ffn_buf
    };
    return b;
}

static void free_gpu_buffers_v5(const GpuBuffersV5 &b) {
    float *all[] = {b.tmp_a, b.tmp_b, b.qkv, b.resid1, b.ffn_buf};
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

// Enqueues one forward pass using a single large QKV GEMM, strided attention
// (zero copies), ping-pong buffers, fused Res1+LN2, and in-place GELU V2.
static void gpu_forward_v5(int version, AttentionKernel attention, cublasHandle_t cublas,
                           const Params &d, const GpuBuffersV5 &b) {
    // 1. LN1 (d.x -> b.tmp_a) and single large QKV GEMM (b.tmp_a -> b.qkv [ROWS, 3*C]).
    layernorm_forward(version, b.tmp_a, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.tmp_a, d.qkv_w, ROWS, C, 3 * C);

    // 2. Strided causal attention reading Q/K/V directly from b.qkv -> b.tmp_a (0 D2D copies).
    if (attention == AttentionKernel::Tiled) {
        attention_forward_v2(b.tmp_a, b.qkv, b.qkv + C, b.qkv + 2 * C, B, T, NH, HS, 3 * C, STREAM_ZERO);
    } else {
        attention_strided_qkv_naive_forward(b.tmp_a, b.qkv, B, T, NH, HS, STREAM_ZERO);
    }

    // 3. Output projection (b.tmp_a -> b.tmp_b).
    linear_forward_cublas(cublas, b.tmp_b, b.tmp_a, d.attn_proj_w, ROWS, C, C);

    // 4. Fused Residual 1 + LayerNorm 2: (d.x + b.tmp_b) -> b.resid1 & b.tmp_a (ln2_out).
    constexpr int fused_block = 64;
    fused_residual_layernorm_forward(
        b.resid1, b.tmp_a, d.x, b.tmp_b, d.ln2_w, d.ln2_b,
        ROWS, C, EPS, fused_block, STREAM_ZERO);

    // 5. FFN1 -> in-place GELU V2 (float4) -> FFN2 -> Residual 2 (final output in b.tmp_a).
    linear_forward_cublas(cublas, b.ffn_buf, b.tmp_a, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(2, b.ffn_buf, b.ffn_buf, ROWS * FFN);
    linear_forward_cublas(cublas, b.tmp_b, b.ffn_buf, d.ffn2_w, ROWS, FFN, C);
    residual_forward(residual_version_for(version), b.tmp_a, b.resid1, b.tmp_b, ROWS * C);
}

} // namespace

void run_gpu_v5_strided_qkv(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights, allocate 5 buffers, init cuBLAS.
    Params d = copy_params_to_device(h);
    GpuBuffersV5 b = make_gpu_buffers_v5();

    cublasHandle_t cublas;
    PIPELINE_CUBLAS_CHECK(cublasCreate(&cublas));

    // Untimed warm-up pass.
    gpu_forward_v5(version, attention, cublas, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: GPU_REPS consecutive forward passes measured on Stream 0.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, STREAM_ZERO));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward_v5(version, attention, cublas, d, b);
    CUDA_CHECK(cudaEventRecord(stop, STREAM_ZERO));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v5-strided_qkv): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Final output resides in b.tmp_a.
    CUDA_CHECK(cudaMemcpy(out, b.tmp_a, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up GPU resources.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(cublas));
    free_gpu_buffers_v5(b);
    free_device_params(d);
}
