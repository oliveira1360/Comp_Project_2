// Pipeline V7 (Batch Pipelining across Multiple CUDA Streams):
// exploits the fact that the B = 8 sequences in a batch are 100% independent
// across every operation in the transformer block (LayerNorm, Linear, Causal
// Self-Attention, Residual, and GELU).
//
// Execution flow (NUM_STREAMS = 2, B_CHUNK = 4 sequences = 512 rows per stream):
//   Stream 0 (batch 0..3): [LN1a][QKVa][Attna][Proja][Res1+LN2a][F1a][Ga][F2a][R2a]
//   Stream 1 (batch 4..7): [LN1b][QKVb][Attnb][Proj b][Res1+LN2b][F1b][Gb][F2b][R2b]
//
// Design details:
// - Uses V5's 5-buffer (~10 MB) strided-QKV + fused layout, partitioned into
//   disjoint row slices per stream so Stream 0 and Stream 1 never alias.
// - Each stream owns a dedicated cublasHandle_t bound via cublasSetStream().
// - Accurate multi-stream timing: Stream 1 waits for `start` recorded on
//   Stream 0, and `stop` on Stream 0 waits for Stream 1's completion event.
// - Great experimental comparison vs. V5 for the report (Concurrent Grids,
//   Compar-Lec10-12.pdf p. 76-77): checks whether overlapping small kernels
//   improves SM utilization or whether the GPU is already saturated.

#include <cstdio>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

static constexpr int NUM_STREAMS = 2;
static_assert(B % NUM_STREAMS == 0, "Batch size B must be divisible by NUM_STREAMS");
static constexpr int B_CHUNK = B / NUM_STREAMS;
static constexpr int ROWS_CHUNK = B_CHUNK * T;

// 5 full-batch buffers (~10 MB total), sliced disjointly across streams:
// Stream `s` owns rows [s * ROWS_CHUNK .. (s + 1) * ROWS_CHUNK - 1].
struct GpuBuffersV7 {
    float *tmp_a;    // [ROWS, C]   (1 MB) ping-pong scratch + contiguous final output
    float *tmp_b;    // [ROWS, C]   (1 MB) ping-pong scratch
    float *qkv;      // [ROWS, 3*C] (3 MB) interleaved [Q | K | V] per row
    float *resid1;   // [ROWS, C]   (1 MB) kept alive from Res1 until Res2
    float *ffn_buf;  // [ROWS, FFN] (4 MB) shared by FFN1 and in-place GELU
};

 GpuBuffersV7 make_gpu_buffers_v7() {
    const GpuBuffersV7 b{
        device_alloc(ROWS * C),      // tmp_a
        device_alloc(ROWS * C),      // tmp_b
        device_alloc(ROWS * 3 * C),  // qkv
        device_alloc(ROWS * C),      // resid1
        device_alloc(ROWS * FFN)     // ffn_buf
    };
    return b;
}

 void free_gpu_buffers_v7(const GpuBuffersV7 &b) {
    float *all[] = {b.tmp_a, b.tmp_b, b.qkv, b.resid1, b.ffn_buf};
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

// Enqueues one independent batch chunk `chunk_idx` (B_CHUNK sequences = ROWS_CHUNK rows)
// onto its dedicated non-blocking stream and cuBLAS handle.
 void enqueue_chunk_v7(int chunk_idx, int version, AttentionKernel attention,
                             cublasHandle_t cublas, cudaStream_t stream,
                             const Params &d, const GpuBuffersV7 &b) {
    // Disjoint per-chunk buffer slices (weights in `d` are read-only and shared).
    const std::size_t row_off = static_cast<std::size_t>(chunk_idx) * ROWS_CHUNK;
    const float *x_s = d.x + row_off * C;
    float *tmp_a_s = b.tmp_a + row_off * C;
    float *tmp_b_s = b.tmp_b + row_off * C;
    float *qkv_s = b.qkv + row_off * 3 * C;
    float *resid1_s = b.resid1 + row_off * C;
    float *ffn_buf_s = b.ffn_buf + row_off * FFN;

    // 1. LN1 (x_s -> tmp_a_s) and QKV GEMM for this batch chunk (tmp_a_s -> qkv_s [ROWS_CHUNK, 3*C]).
    layernorm_forward(version, tmp_a_s, x_s, d.ln1_w, d.ln1_b, ROWS_CHUNK, C, EPS, stream);
    linear_forward_cublas(cublas, qkv_s, tmp_a_s, d.qkv_w, ROWS_CHUNK, C, 3 * C);

    // 2. Strided causal self-attention over B_CHUNK sequences (qkv_s -> tmp_a_s).
    if (attention == AttentionKernel::Tiled) {
        attention_forward_v2(tmp_a_s, qkv_s, qkv_s + C, qkv_s + 2 * C, B_CHUNK, T, NH, HS, 3 * C, stream);
    } else {
        attention_strided_qkv_naive_forward(tmp_a_s, qkv_s, B_CHUNK, T, NH, HS, stream);
    }

    // 3. Output projection (tmp_a_s -> tmp_b_s).
    linear_forward_cublas(cublas, tmp_b_s, tmp_a_s, d.attn_proj_w, ROWS_CHUNK, C, C);

    // 4. Fused Residual 1 + LayerNorm 2: (x_s + tmp_b_s) -> resid1_s & tmp_a_s.
    constexpr int fused_block = 64;
    fused_residual_layernorm_forward(
        resid1_s, tmp_a_s, x_s, tmp_b_s, d.ln2_w, d.ln2_b,
        ROWS_CHUNK, C, EPS, fused_block, stream);

    // 5. FFN1 -> in-place GELU V2 (float4) -> FFN2 -> Residual 2 (final output in tmp_a_s).
    linear_forward_cublas(cublas, ffn_buf_s, tmp_a_s, d.ffn1_w, ROWS_CHUNK, C, FFN);
    gelu_forward(2, ffn_buf_s, ffn_buf_s, ROWS_CHUNK * FFN, stream);
    linear_forward_cublas(cublas, tmp_b_s, ffn_buf_s, d.ffn2_w, ROWS_CHUNK, FFN, C);
    residual_forward(residual_version_for(version), tmp_a_s, resid1_s, tmp_b_s, ROWS_CHUNK * C, stream);
}

} // namespace

void run_gpu_v7_batch_streams(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights, allocate 5 buffers, create NUM_STREAMS streams & cuBLAS handles.
    Params d = copy_params_to_device(h);
    GpuBuffersV7 b = make_gpu_buffers_v7();

    cudaStream_t streams[NUM_STREAMS];
    cublasHandle_t cublas[NUM_STREAMS];
    cudaEvent_t ev_done[NUM_STREAMS];
    for (int s = 0; s < NUM_STREAMS; s++) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking));
        PIPELINE_CUBLAS_CHECK(cublasCreate(&cublas[s]));
        PIPELINE_CUBLAS_CHECK(cublasSetStream(cublas[s], streams[s]));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_done[s], cudaEventDisableTiming));
    }

    // Untimed warm-up across all batch streams.
    for (int s = 0; s < NUM_STREAMS; s++) enqueue_chunk_v7(s, version, attention, cublas[s], streams[s], d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: synchronize start and stop across all non-blocking streams via events
    // so elapsed time accurately spans the slowest stream across all GPU_REPS passes.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int s = 1; s < NUM_STREAMS; s++) {
        CUDA_CHECK(cudaStreamWaitEvent(streams[s], start, DEFAULT_CUDA_FLAGS));
    }

    for (int i = 0; i < GPU_REPS; i++) {
        for (int s = 0; s < NUM_STREAMS; s++) {
            enqueue_chunk_v7(s, version, attention, cublas[s], streams[s], d, b);
        }
    }

    // Join all secondary streams back into streams[0] before recording `stop`.
    for (int s = 1; s < NUM_STREAMS; s++) {
        CUDA_CHECK(cudaEventRecord(ev_done[s], streams[s]));
        CUDA_CHECK(cudaStreamWaitEvent(streams[0], ev_done[s], DEFAULT_CUDA_FLAGS));
    }
    CUDA_CHECK(cudaEventRecord(stop, streams[0]));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v7-batch_streams): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Both streams wrote their disjoint halves directly into contiguous b.tmp_a.
    CUDA_CHECK(cudaMemcpy(out, b.tmp_a, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up GPU resources.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    for (int s = 0; s < NUM_STREAMS; s++) {
        CUDA_CHECK(cudaEventDestroy(ev_done[s]));
        PIPELINE_CUBLAS_CHECK(cublasDestroy(cublas[s]));
        CUDA_CHECK(cudaStreamDestroy(streams[s]));
    }
    free_gpu_buffers_v7(b);
    free_device_params(d);
}
