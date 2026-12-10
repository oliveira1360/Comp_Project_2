// Pipeline V4 (Aggressive Ping-Pong Buffer Reuse + Fused Res1+LN2 + GELU V2):
// builds on V3 and cuts intermediate VRAM footprint by more than half:
//
//   V0: 13 buffers (~21 MB) -> V3: 11 buffers (~14 MB) -> V4: 7 buffers (~10 MB)
//
// Key improvements over V3:
//   1. Ping-pong reuse of two [ROWS, C] scratch buffers (tmp_a, tmp_b):
//        LN1 -> tmp_a -> (3 concurrent Q/K/V GEMMs -> q, k, v)
//        Attention -> tmp_a -> Output Proj -> tmp_b
//        Fused Res1+LN2 -> resid1 & tmp_a -> FFN1 -> ffn_buf
//        In-place GELU V2 (float4) -> ffn_buf -> FFN2 -> tmp_b
//        Residual 2 (resid1 + tmp_b) -> tmp_a (final output)
//      Smaller active working set improves L2 cache hit rate.
//   2. Per-op kernel version selection (README.md recommendation):
//      explicitly invokes gelu_forward(2, ...) to use the vectorized float4
//      GELU kernel while preserving `version` for the remaining ops.
//   3. Tuned block size (64 threads/block -> 16 blocks for ROWS=1024) on the
//      fused Res1+LN2 kernel to spread rows across more SMs than block=128 (8 blocks).

#include <cstdio>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

// 7 intermediate device buffers (~10 MB total, down from 21 MB in V0).
struct GpuBuffersV4 {
    float *tmp_a;    // [ROWS, C]  (1 MB) ping-pong scratch + final output
    float *tmp_b;    // [ROWS, C]  (1 MB) ping-pong scratch
    float *q;        // [ROWS, C]  (1 MB)
    float *k;        // [ROWS, C]  (1 MB)
    float *v;        // [ROWS, C]  (1 MB)
    float *resid1;   // [ROWS, C]  (1 MB) kept alive from Res1 until Res2
    float *ffn_buf;  // [ROWS, FFN] (4 MB) shared by FFN1 and in-place GELU
};

struct StreamCtxV4 {
    cudaStream_t sQ, sK, sV;
    cublasHandle_t cublas_main, cublas_q, cublas_k, cublas_v;
    cudaEvent_t ev_ln1, ev_q, ev_k, ev_v;
};

// Fused Residual 1 + LayerNorm 2 kernel:
//   resid_out[row, c] = a[row, c] + b[row, c]
//   ln_out[row, c]    = LayerNorm(resid_out[row, :]) * weight[c] + bias[c]
__global__ static void fused_residual_layernorm_kernel_v4(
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

        // Pass 1: fused residual addition and mean accumulation.
        float mean = 0.0f;
        for (int c = 0; c < channels; c++) {
            const float r = a_row[c] + b_row[c];
            r_row[c] = r;
            mean += r;
        }
        mean /= static_cast<float>(channels);

        // Pass 2: variance accumulation (r_row remains warm in L1/L2 cache).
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

static GpuBuffersV4 make_gpu_buffers_v4() {
    GpuBuffersV4 b{
        device_alloc(ROWS * C),    // tmp_a
        device_alloc(ROWS * C),    // tmp_b
        device_alloc(ROWS * C),    // q
        device_alloc(ROWS * C),    // k
        device_alloc(ROWS * C),    // v
        device_alloc(ROWS * C),    // resid1
        device_alloc(ROWS * FFN)   // ffn_buf
    };
    return b;
}

static void free_gpu_buffers_v4(const GpuBuffersV4 &b) {
    float *all[] = {b.tmp_a, b.tmp_b, b.q, b.k, b.v, b.resid1, b.ffn_buf};
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

static StreamCtxV4 make_stream_ctx_v4() {
    StreamCtxV4 ctx{};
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

static void free_stream_ctx_v4(const StreamCtxV4 &ctx) {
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

// Enqueues one forward pass using ping-pong buffers, concurrent Q/K/V GEMMs,
// fused Res1+LN2, and vectorized GELU V2 (float4) in place.
static void gpu_forward_v4(int version, AttentionKernel attention, const StreamCtxV4 &ctx,
                           const Params &d, const GpuBuffersV4 &b) {
    // 1. LN1: d.x -> b.tmp_a.
    layernorm_forward(version, b.tmp_a, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);

    // 2. FORK: signal on GPU when b.tmp_a (ln1_out) is ready.
    CUDA_CHECK(cudaEventRecord(ctx.ev_ln1, 0));

    // 3. Concurrent Q, K, V projections reading b.tmp_a -> b.q, b.k, b.v.
    CUDA_CHECK(cudaStreamWaitEvent(ctx.sQ, ctx.ev_ln1, 0));
    linear_forward_cublas(ctx.cublas_q, b.q, b.tmp_a, d.qkv_w + 0 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_q, ctx.sQ));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sK, ctx.ev_ln1, 0));
    linear_forward_cublas(ctx.cublas_k, b.k, b.tmp_a, d.qkv_w + 1 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_k, ctx.sK));

    CUDA_CHECK(cudaStreamWaitEvent(ctx.sV, ctx.ev_ln1, 0));
    linear_forward_cublas(ctx.cublas_v, b.v, b.tmp_a, d.qkv_w + 2 * C * C, ROWS, C, C);
    CUDA_CHECK(cudaEventRecord(ctx.ev_v, ctx.sV));

    // 4. JOIN: Stream 0 waits for Q, K, V (after this point, b.tmp_a is free to reuse).
    CUDA_CHECK(cudaStreamWaitEvent(0, ctx.ev_q, 0));
    CUDA_CHECK(cudaStreamWaitEvent(0, ctx.ev_k, 0));
    CUDA_CHECK(cudaStreamWaitEvent(0, ctx.ev_v, 0));

    // 5. Attention (writes b.tmp_a) -> Output projection (b.tmp_a -> b.tmp_b).
    attention_forward(static_cast<int>(attention), b.tmp_a, b.q, b.k, b.v, B, T, NH, HS);
    linear_forward_cublas(ctx.cublas_main, b.tmp_b, b.tmp_a, d.attn_proj_w, ROWS, C, C);

    // 6. Fused Residual 1 + LayerNorm 2: (d.x + b.tmp_b) -> b.resid1 and b.tmp_a (ln2_out).
    //    Uses block = 64 -> 16 blocks for ROWS = 1024 to improve SM distribution.
    constexpr int block = 64;
    const int grid = (ROWS + block - 1) / block;
    fused_residual_layernorm_kernel_v4<<<grid, block>>>(
        b.resid1, b.tmp_a, d.x, b.tmp_b, d.ln2_w, d.ln2_b, ROWS, C, EPS);
    CUDA_CHECK(cudaGetLastError());

    // 7. FFN path: FFN1 (b.tmp_a -> b.ffn_buf) -> in-place GELU V2 (float4)
    //              -> FFN2 (b.ffn_buf -> b.tmp_b) -> Residual 2 (b.resid1 + b.tmp_b -> b.tmp_a).
    linear_forward_cublas(ctx.cublas_main, b.ffn_buf, b.tmp_a, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(2, b.ffn_buf, b.ffn_buf, ROWS * FFN); // Per-op best kernel: float4 V2
    linear_forward_cublas(ctx.cublas_main, b.tmp_b, b.ffn_buf, d.ffn2_w, ROWS, FFN, C);
    residual_forward(version, b.tmp_a, b.resid1, b.tmp_b, ROWS * C);
}

} // namespace

void run_gpu_v4_mem_reuse(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights, allocate 7 ping-pong buffers, streams, cuBLAS, events.
    Params d = copy_params_to_device(h);
    GpuBuffersV4 b = make_gpu_buffers_v4();
    StreamCtxV4 ctx = make_stream_ctx_v4();

    // Untimed warm-up pass.
    gpu_forward_v4(version, attention, ctx, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: GPU_REPS consecutive forward passes measured on Stream 0.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, 0));
    for (int i = 0; i < GPU_REPS; i++) gpu_forward_v4(version, attention, ctx, d, b);
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v4-mem_reuse): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Final output resides in b.tmp_a.
    CUDA_CHECK(cudaMemcpy(out, b.tmp_a, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up GPU resources.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    free_stream_ctx_v4(ctx);
    free_gpu_buffers_v4(b);
    free_device_params(d);
}
