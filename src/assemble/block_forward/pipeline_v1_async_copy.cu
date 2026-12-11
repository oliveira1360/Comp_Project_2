// Pipeline V1 (Async Q/K/V Split): overlaps the three independent D2D
// cudaMemcpy2D slices (Q, K, V) across three non-blocking CUDA streams,
// coordinated purely on the GPU via CUDA events (Fork & Join).
//
// Execution flow:
//   Stream 0: [LN1] -> [QKV GEMM 3*C] --(ev_qkv)-----------------(join)--> [Attention] -> ...
//                                          |                          ^
//   Stream Q:                              +-> [cudaMemcpy2DAsync Q] -+ (ev_q)
//   Stream K:                              +-> [cudaMemcpy2DAsync K] -+ (ev_k)
//   Stream V:                              +-> [cudaMemcpy2DAsync V] -+ (ev_v)
//
// Notes:
// - Streams are created with cudaStreamNonBlocking so they do not implicitly
//   serialize with Stream 0; all ordering is enforced explicitly via events.
// - No pinned host memory is needed here because all three copies are
//   device-to-device (VRAM -> VRAM).

#include <cstdio>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

// Dedicated intermediate device buffers (same 13 buffers as V0, ~21 MB total).
struct GpuBuffersV1 {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};

// Reusable streams and lightweight synchronization events created once in
// run_gpu_v1_async_copy (outside the timed loop).
struct StreamCtxV1 {
    cudaStream_t sQ, sK, sV;
    cudaEvent_t ev_qkv, ev_q, ev_k, ev_v;
};

static GpuBuffersV1 make_gpu_buffers_v1() {
    GpuBuffersV1 b{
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

static void free_gpu_buffers_v1(const GpuBuffersV1 &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

static StreamCtxV1 make_stream_ctx_v1() {
    StreamCtxV1 ctx{};
    // Non-blocking streams avoid implicit synchronization barriers with Stream 0.
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sQ, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sK, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sV, cudaStreamNonBlocking));

    // DisableTiming makes sync-only events lighter weight on the GPU.
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_qkv, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_q, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_k, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_v, cudaEventDisableTiming));
    return ctx;
}

static void free_stream_ctx_v1(const StreamCtxV1 &ctx) {
    CUDA_CHECK(cudaEventDestroy(ctx.ev_qkv));
    CUDA_CHECK(cudaEventDestroy(ctx.ev_q));
    CUDA_CHECK(cudaEventDestroy(ctx.ev_k));
    CUDA_CHECK(cudaEventDestroy(ctx.ev_v));
    CUDA_CHECK(cudaStreamDestroy(ctx.sQ));
    CUDA_CHECK(cudaStreamDestroy(ctx.sK));
    CUDA_CHECK(cudaStreamDestroy(ctx.sV));
}

// Enqueues one forward pass using async D2D copies across sQ, sK, sV.
// Host never stalls inside this function; all stream dependencies live on GPU.
static void gpu_forward_v1(int version, AttentionKernel attention, cublasHandle_t cublas,
                           const StreamCtxV1 &ctx,
                           const Params &d, const GpuBuffersV1 &b) {
    // 1. Pre-attention LayerNorm and fused QKV projection on Stream 0.
    layernorm_forward(version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    // 2. FORK: signal on GPU when b.qkv is ready to be read by sQ, sK, sV.
    CUDA_CHECK(cudaEventRecord(ctx.ev_qkv, STREAM_ZERO));

    // 3. Launch the three strided D2D copies concurrently on three streams.
    //    Each stream waits for ev_qkv on GPU, copies its slice, and records its completion event.
    CUDA_CHECK(cudaStreamWaitEvent(ctx.sQ, ctx.ev_qkv, DEFAULT_CUDA_FLAGS));
    CUDA_CHECK(cudaMemcpy2DAsync(b.q, C * sizeof(float), b.qkv + 0 * C, 3 * C * sizeof(float),
                                 C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice, ctx.sQ));
    CUDA_CHECK(cudaEventRecord(ctx.ev_q, ctx.sQ));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sK, ctx.ev_qkv, DEFAULT_CUDA_FLAGS));
    CUDA_CHECK(cudaMemcpy2DAsync(b.k, C * sizeof(float), b.qkv + 1 * C, 3 * C * sizeof(float),
                                 C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice, ctx.sK));
    CUDA_CHECK(cudaEventRecord(ctx.ev_k, ctx.sK));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sV, ctx.ev_qkv, DEFAULT_CUDA_FLAGS));
    CUDA_CHECK(cudaMemcpy2DAsync(b.v, C * sizeof(float), b.qkv + 2 * C, 3 * C * sizeof(float),
                                 C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice, ctx.sV));
    CUDA_CHECK(cudaEventRecord(ctx.ev_v, ctx.sV));

    // 4. JOIN: Stream 0 waits on GPU for all three slices before running attention.
    CUDA_CHECK(cudaStreamWaitEvent(STREAM_ZERO, ctx.ev_q, DEFAULT_CUDA_FLAGS));
    CUDA_CHECK(cudaStreamWaitEvent(STREAM_ZERO, ctx.ev_k, DEFAULT_CUDA_FLAGS));
    CUDA_CHECK(cudaStreamWaitEvent(STREAM_ZERO, ctx.ev_v, DEFAULT_CUDA_FLAGS));

    // 5. Attention, output projection, residual add, and FFN path on Stream 0.
    attention_forward(static_cast<int>(attention), b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(cublas, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    residual_forward(residual_version_for(version), b.resid1, d.x, b.attn_proj_out, ROWS * C);

    layernorm_forward(version, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    linear_forward_cublas(cublas, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(gelu_version_for(version), b.gelu_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(cublas, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(residual_version_for(version), b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

} // namespace

void run_gpu_v1_async_copy(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights, allocate buffers, streams, events, cuBLAS.
    Params d = copy_params_to_device(h);
    GpuBuffersV1 b = make_gpu_buffers_v1();
    StreamCtxV1 ctx = make_stream_ctx_v1();

    cublasHandle_t cublas;
    PIPELINE_CUBLAS_CHECK(cublasCreate(&cublas));

    // Untimed warm-up pass.
    gpu_forward_v1(version, attention, cublas, ctx, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: Stream 0 joins sQ/sK/sV inside every iteration, so start/stop
    // on Stream 0 accurately spans the entire work of all GPU_REPS passes.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, STREAM_ZERO));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward_v1(version, attention, cublas, ctx, d, b);
    CUDA_CHECK(cudaEventRecord(stop, STREAM_ZERO));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v1-async_copy): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Copy final result back to host for CPU reference validation.
    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up GPU resources.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(cublas));
    free_stream_ctx_v1(ctx);
    free_gpu_buffers_v1(b);
    free_device_params(d);
}
