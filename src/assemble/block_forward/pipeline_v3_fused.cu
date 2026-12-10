// Pipeline V3 (V2 + Kernel Fusion + In-Place GELU): builds on V2's concurrent
// Q/K/V projections and adds two memory-traffic optimizations:
//
//   1. Fused Residual 1 + LayerNorm 2 kernel:
//      Instead of launching residual_forward (writes b.resid1 to VRAM) followed
//      by layernorm_forward (re-reads b.resid1 from VRAM), one kernel computes
//      r = d.x + b.attn_proj_out, stores b.resid1 = r (needed later by Res2),
//      and immediately accumulates mean/variance/normalized b.ln2_out.
//      Saves 1 kernel launch and keeps b.resid1 warm in L1/L2 cache.
//
//   2. In-place GELU:
//      gelu_forward is element-wise, so it overwrites b.ffn1_out in place.
//      Eliminates b.gelu_out (-4 MB VRAM; -7 MB total vs. V0).

#include <cstdio>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

// 11 intermediate device buffers (~14 MB total): b.qkv (-3 MB) and b.gelu_out (-4 MB) removed.
struct GpuBuffersV3 {
    float *ln1_out, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *ffn2_out, *resid2;
};

struct StreamCtxV3 {
    cudaStream_t sQ, sK, sV;
    cublasHandle_t cublas_main, cublas_q, cublas_k, cublas_v;
    cudaEvent_t ev_ln1, ev_q, ev_k, ev_v;
};

// Fused Residual Add + LayerNorm kernel (1 thread per row, matching V1 baseline
// granularity for a fair pipeline-level fusion comparison):
//   resid_out[row, c] = a[row, c] + b[row, c]
//   ln_out[row, c]    = LayerNorm(resid_out[row, :]) * weight[c] + bias[c]
__global__ static void fused_residual_layernorm_kernel(
    float *resid_out, float *ln_out,
    const float *a, const float *b,
    const float *weight, const float *bias,
    int rows, int channels, float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const int offset = row * channels;
        const float *a_row = a + offset;
        const float *b_row = b + offset;
        float *r_row = resid_out + offset;
        float *y_row = ln_out + offset;

        // Pass 1: fused residual addition + mean accumulation.
        // Saves r_row[c] to global memory because Residual 2 still needs b.resid1.
        float mean = 0.0f;
        for (int c = 0; c < channels; c++) {
            const float r = a_row[c] + b_row[c];
            r_row[c] = r;
            mean += r;
        }
        mean /= static_cast<float>(channels);

        // Pass 2: variance accumulation (r_row stays hot in L1/L2 cache).
        float var = 0.0f;
        for (int c = 0; c < channels; c++) {
            const float d = r_row[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(channels);

        // Pass 3: normalize and apply affine weight/bias.
        const float rstd = 1.0f / sqrtf(var + eps);
        for (int c = 0; c < channels; c++) {
            y_row[c] = (r_row[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

static GpuBuffersV3 make_gpu_buffers_v3() {
    GpuBuffersV3 b{
        device_alloc(ROWS * C),    // ln1_out
        device_alloc(ROWS * C),    // q
        device_alloc(ROWS * C),    // k
        device_alloc(ROWS * C),    // v
        device_alloc(ROWS * C),    // attn_out
        device_alloc(ROWS * C),    // attn_proj_out
        device_alloc(ROWS * C),    // resid1
        device_alloc(ROWS * C),    // ln2_out
        device_alloc(ROWS * FFN),  // ffn1_out (also holds in-place GELU output)
        device_alloc(ROWS * C),    // ffn2_out
        device_alloc(ROWS * C)     // resid2 (final block output)
    };
    return b;
}

static void free_gpu_buffers_v3(const GpuBuffersV3 &b) {
    float *all[] = {
        b.ln1_out, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.ffn2_out, b.resid2
    };
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

static StreamCtxV3 make_stream_ctx_v3() {
    StreamCtxV3 ctx{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sQ, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sK, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&ctx.sV, cudaStreamNonBlocking));

    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_main));
    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_q));
    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_k));
    PIPELINE_CUBLAS_CHECK(cublasCreate(&ctx.cublas_v));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(ctx.cublas_q, ctx.sQ));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(ctx.cublas_k, ctx.sK));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(ctx.cublas_v, ctx.sV));

    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_ln1, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_q, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_k, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ctx.ev_v, cudaEventDisableTiming));
    return ctx;
}

static void free_stream_ctx_v3(const StreamCtxV3 &ctx) {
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

// Enqueues one forward pass combining concurrent Q/K/V GEMMs, fused Res1+LN2,
// and in-place GELU.
static void gpu_forward_v3(int version, AttentionKernel attention, const StreamCtxV3 &ctx,
                           const Params &d, const GpuBuffersV3 &b) {
    // 1. Pre-attention LayerNorm on Stream 0.
    layernorm_forward(version, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);

    // 2. FORK: signal on GPU when b.ln1_out is ready for Q, K, V projections.
    CUDA_CHECK(cudaEventRecord(ctx.ev_ln1, 0));

    // 3. Concurrent Q, K, V projections directly into b.q, b.k, b.v (0 D2D copies).
    CUDA_CHECK(cudaStreamWaitEvent(ctx.sQ, ctx.ev_ln1, 0));
    linear_forward_cublas(ctx.cublas_q, b.q, b.ln1_out, d.qkv_w + 0 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_q, ctx.sQ));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sK, ctx.ev_ln1, 0));
    linear_forward_cublas(ctx.cublas_k, b.k, b.ln1_out, d.qkv_w + 1 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_k, ctx.sK));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sV, ctx.ev_ln1, 0));
    linear_forward_cublas(ctx.cublas_v, b.v, b.ln1_out, d.qkv_w + 2 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_v, ctx.sV));

    // 4. JOIN: Stream 0 waits on GPU for Q, K, V before attention.
    CUDA_CHECK(cudaStreamWaitEvent(0, ctx.ev_q, 0));
    CUDA_CHECK(cudaStreamWaitEvent(0, ctx.ev_k, 0));
    CUDA_CHECK(cudaStreamWaitEvent(0, ctx.ev_v, 0));

    // 5. Attention and output projection on Stream 0.
    attention_forward(static_cast<int>(attention), b.attn_out, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(ctx.cublas_main, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);

    // 6. Fused Residual 1 + LayerNorm 2 in a single kernel launch.
    constexpr int block = 128;
    const int grid = (ROWS + block - 1) / block;
    fused_residual_layernorm_kernel<<<grid, block>>>(
        b.resid1, b.ln2_out, d.x, b.attn_proj_out, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    CUDA_CHECK(cudaGetLastError());

    // 7. FFN with in-place GELU (reuses b.ffn1_out, avoiding b.gelu_out allocation).
    linear_forward_cublas(ctx.cublas_main, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(version, b.ffn1_out, b.ffn1_out, ROWS * FFN);
    linear_forward_cublas(ctx.cublas_main, b.ffn2_out, b.ffn1_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward(version, b.resid2, b.resid1, b.ffn2_out, ROWS * C);
}

} // namespace

void run_gpu_v3_fused(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights, allocate 11 buffers, streams, cuBLAS handles, events.
    Params d = copy_params_to_device(h);
    GpuBuffersV3 b = make_gpu_buffers_v3();
    StreamCtxV3 ctx = make_stream_ctx_v3();

    // Untimed warm-up pass.
    gpu_forward_v3(version, attention, ctx, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: GPU_REPS consecutive forward passes measured on Stream 0.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, 0));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward_v3(version, attention, ctx, d, b);
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v3-fused): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Copy final result back to host for CPU reference validation.
    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up GPU resources.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    free_stream_ctx_v3(ctx);
    free_gpu_buffers_v3(b);
    free_device_params(d);
}
