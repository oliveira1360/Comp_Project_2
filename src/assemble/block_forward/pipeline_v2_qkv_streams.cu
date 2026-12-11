// Pipeline V2 (Concurrent Q/K/V Projections — Zero Copies): eliminates the
// intermediate b.qkv buffer (-3 MB VRAM) and all three D2D cudaMemcpy2D calls
// by splitting the [ROWS, 3*C] QKV GEMM into three concurrent [ROWS, C] GEMMs
// targeting b.q, b.k, and b.v directly on three separate CUDA streams.
//
// Why the weight slices match identically:
//   d.qkv_w is stored row-major as [3*C, C], i.e., three contiguous [C, C] blocks:
//     W_Q = d.qkv_w + 0 * C * C  ->  b.q = b.ln1_out @ W_Q^T
//     W_K = d.qkv_w + 1 * C * C  ->  b.k = b.ln1_out @ W_K^T
//     W_V = d.qkv_w + 2 * C * C  ->  b.v = b.ln1_out @ W_V^T
//
// Execution flow:
//   Stream 0: [LN1] --(ev_ln1)-------------------------(join)--> [Attention] -> ...
//                        |                                ^
//   Stream Q:            +-> [GEMM Q -> b.q] --(ev_q)-----+
//   Stream K:            +-> [GEMM K -> b.k] --(ev_k)-----+  (3 cuBLAS handles,
//   Stream V:            +-> [GEMM V -> b.v] --(ev_v)-----+   0 cudaMemcpy2D!)

#include <cstdio>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

// 12 intermediate device buffers (~18 MB total): b.qkv is eliminated.
struct GpuBuffersV2 {
    float *ln1_out, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};

// Dedicated streams, per-stream cuBLAS handles, and GPU sync events.
// Using one cuBLAS handle per stream avoids internal workspace contention
// so the three GEMMs can overlap concurrently on the GPU.
struct StreamCtxV2 {
    cudaStream_t sQ, sK, sV;
    cublasHandle_t cublas_main, cublas_q, cublas_k, cublas_v;
    cudaEvent_t ev_ln1, ev_q, ev_k, ev_v;
};

static GpuBuffersV2 make_gpu_buffers_v2() {
    GpuBuffersV2 b{
        device_alloc(ROWS * C),    // ln1_out
        device_alloc(ROWS * C),    // q (written directly by Stream Q)
        device_alloc(ROWS * C),    // k (written directly by Stream K)
        device_alloc(ROWS * C),    // v (written directly by Stream V)
        device_alloc(ROWS * C),    // attn_out
        device_alloc(ROWS * C),    // attn_proj_out
        device_alloc(ROWS * C),    // resid1
        device_alloc(ROWS * C),    // ln2_out
        device_alloc(ROWS * FFN),  // ffn1_out
        device_alloc(ROWS * FFN),  // gelu_out
        device_alloc(ROWS * C),    // ffn2_out
        device_alloc(ROWS * C)     // resid2 (final block output)
    };
    return b;
}

static void free_gpu_buffers_v2(const GpuBuffersV2 &b) {
    float *all[] = {
        b.ln1_out, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

static StreamCtxV2 make_stream_ctx_v2() {
    StreamCtxV2 ctx{};
    // Create non-blocking streams for concurrent Q, K, V projections.
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sQ, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sK, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sV, cudaStreamNonBlocking));

    // Create cuBLAS handles and bind each Q/K/V handle permanently to its stream.
    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_main));
    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_q));
    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_k));
    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_v));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(ctx.cublas_q, ctx.sQ));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(ctx.cublas_k, ctx.sK));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(ctx.cublas_v, ctx.sV));

    // Create lightweight sync-only events for Fork & Join.
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_ln1, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_q, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_k, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_v, cudaEventDisableTiming));
    return ctx;
}

static void free_stream_ctx_v2(const StreamCtxV2 &ctx) {
    CUDA_CHECK(cudaEventDestroy(ctx.ev_ln1));
    CUDA_CHECK(cudaEventDestroy(ctx.ev_q));
    CUDA_CHECK(cudaEventDestroy(ctx.ev_k));
    CUDA_CHECK(cudaEventDestroy(ctx.ev_v));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(ctx.cublas_main));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(ctx.cublas_q));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(ctx.cublas_k));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(ctx.cublas_v));
    CUDA_CHECK(cudaStreamDestroy(ctx.sQ));
    CUDA_CHECK(cudaStreamDestroy(ctx.sK));
    CUDA_CHECK(cudaStreamDestroy(ctx.sV));
}

// Enqueues one forward pass with concurrent Q, K, V GEMMs and zero D2D copies.
static void gpu_forward_v2(int version, AttentionKernel attention, const StreamCtxV2 &ctx,
                           const Params &d, const GpuBuffersV2 &b) {
    // 1. Pre-attention LayerNorm on Stream 0.
    layernorm_forward(version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);

    // 2. FORK: signal on GPU when b.ln1_out is ready for Q, K, and V projections.
    CUDA_CHECK(cudaEventRecord(ctx.ev_ln1, STREAM_ZERO));

    // 3. Launch Q, K, V projections concurrently directly into b.q, b.k, b.v.
    CUDA_CHECK(cudaStreamWaitEvent(ctx.sQ, ctx.ev_ln1, DEFAULT_CUDA_FLAGS));
    linear_forward_cublas(ctx.cublas_q, b.q, b.ln1_out, d.qkv_w + 0 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_q, ctx.sQ));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sK, ctx.ev_ln1, DEFAULT_CUDA_FLAGS));
    linear_forward_cublas(ctx.cublas_k, b.k, b.ln1_out, d.qkv_w + 1 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_k, ctx.sK));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sV, ctx.ev_ln1, DEFAULT_CUDA_FLAGS));
    linear_forward_cublas(ctx.cublas_v, b.v, b.ln1_out, d.qkv_w + 2 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_v, ctx.sV));

    // 4. JOIN: Stream 0 waits on GPU for Q, K, and V before running attention.
    CUDA_CHECK(cudaStreamWaitEvent(STREAM_ZERO, ctx.ev_q, DEFAULT_CUDA_FLAGS));
    CUDA_CHECK(cudaStreamWaitEvent(STREAM_ZERO, ctx.ev_k, DEFAULT_CUDA_FLAGS));
    CUDA_CHECK(cudaStreamWaitEvent(STREAM_ZERO, ctx.ev_v, DEFAULT_CUDA_FLAGS));

    // 5. Attention, output projection, residual add, and FFN path on Stream 0.
    attention_forward(static_cast<int>(attention), b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(ctx.cublas_main, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    residual_forward(residual_version_for(version), b.resid1, d.x, b.attn_proj_out, ROWS * C);

    layernorm_forward(version, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    linear_forward_cublas(ctx.cublas_main, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(gelu_version_for(version), b.gelu_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(ctx.cublas_main, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(residual_version_for(version), b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

} // namespace

void run_gpu_v2_qkv_streams(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights, allocate 12 buffers, streams, cuBLAS handles, events.
    Params d = copy_params_to_device(h);
    GpuBuffersV2 b = make_gpu_buffers_v2();
    StreamCtxV2 ctx = make_stream_ctx_v2();

    // Untimed warm-up pass (initializes all four cuBLAS handles/workspaces).
    gpu_forward_v2(version, attention, ctx, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: GPU_REPS consecutive forward passes measured on Stream 0.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, STREAM_ZERO));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward_v2(version, attention, ctx, d, b);
    CUDA_CHECK(cudaEventRecord(stop, STREAM_ZERO));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v2-qkv_streams): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Copy final result back to host for CPU reference validation.
    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up GPU resources.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    free_stream_ctx_v2(ctx);
    free_gpu_buffers_v2(b);
    free_device_params(d);
}
