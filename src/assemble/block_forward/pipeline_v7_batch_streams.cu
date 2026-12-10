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
#include <cstdlib>
#include <iostream>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

static constexpr int MAX_T_V7 = 256;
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

__global__ static void layernorm_kernel_v7(
    float *out, const float *inp, const float *weight, const float *bias,
    int rows, int channels, float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const float *x = inp + row * channels;
        float *y = out + row * channels;
        float mean = 0.0f;
        for (int c = 0; c < channels; c++) mean += x[c];
        mean /= static_cast<float>(channels);

        float var = 0.0f;
        for (int c = 0; c < channels; c++) {
            const float d = x[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(channels);

        const float rstd = 1.0f / sqrtf(var + eps);
        for (int c = 0; c < channels; c++) {
            y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

__global__ static void attention_strided_qkv_kernel_v7(
    float *out, const float *qkv,
    int batch, int seq_len, int num_heads, int head_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * num_heads * seq_len) return;

    const int t = idx % seq_len;
    const int h = (idx / seq_len) % num_heads;
    const int b = idx / (seq_len * num_heads);

    const std::size_t channels = static_cast<std::size_t>(num_heads) * head_size;
    const std::size_t qkv_stride = 3 * channels;
    const std::size_t head_off = static_cast<std::size_t>(h) * head_size;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_size));

    const float *qt = qkv + (static_cast<std::size_t>(b) * seq_len + t) * qkv_stride + head_off;

    float scores[MAX_T_V7];
    float max_score = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float *kt2 = qkv + (static_cast<std::size_t>(b) * seq_len + t2) * qkv_stride
                               + channels + head_off;
        float dot = 0.0f;
        for (int s = 0; s < head_size; s++) dot += qt[s] * kt2[s];
        dot *= scale;
        scores[t2] = dot;
        if (dot > max_score) max_score = dot;
    }

    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float e = expf(scores[t2] - max_score);
        scores[t2] = e;
        sum += e;
    }
    const float inv_sum = 1.0f / sum;
    for (int t2 = 0; t2 <= t; t2++) scores[t2] *= inv_sum;

    float *ot = out + (static_cast<std::size_t>(b) * seq_len + t) * channels + head_off;
    for (int s = 0; s < head_size; s++) ot[s] = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float *vt2 = qkv + (static_cast<std::size_t>(b) * seq_len + t2) * qkv_stride
                               + 2 * channels + head_off;
        const float w = scores[t2];
        for (int s = 0; s < head_size; s++) ot[s] += w * vt2[s];
    }
}

__global__ static void fused_residual_layernorm_kernel_v7(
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

        float mean = 0.0f;
        for (int c = 0; c < channels; c++) {
            const float r = a_row[c] + b_row[c];
            r_row[c] = r;
            mean += r;
        }
        mean /= static_cast<float>(channels);

        float var = 0.0f;
        for (int c = 0; c < channels; c++) {
            const float d = r_row[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(channels);

        const float rstd = 1.0f / sqrtf(var + eps);
        for (int c = 0; c < channels; c++) {
            y_row[c] = (r_row[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

__device__ static float gelu_eval_v7(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__global__ static void gelu_v2_inplace_kernel_v7(float *data, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n / 4;
    if (i < n4) {
        const float4 x = reinterpret_cast<const float4*>(data)[i];
        float4 y;
        y.x = gelu_eval_v7(x.x);
        y.y = gelu_eval_v7(x.y);
        y.z = gelu_eval_v7(x.z);
        y.w = gelu_eval_v7(x.w);
        reinterpret_cast<float4*>(data)[i] = y;
    }
    const int tail = n4 * 4 + i;
    if (i < n % 4) data[tail] = gelu_eval_v7(data[tail]);
}

__global__ static void residual_kernel_v7(float *out, const float *a, const float *b, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

static GpuBuffersV7 make_gpu_buffers_v7() {
    GpuBuffersV7 b{
        device_alloc(ROWS * C),      // tmp_a
        device_alloc(ROWS * C),      // tmp_b
        device_alloc(ROWS * 3 * C),  // qkv
        device_alloc(ROWS * C),      // resid1
        device_alloc(ROWS * FFN)     // ffn_buf
    };
    return b;
}

static void free_gpu_buffers_v7(const GpuBuffersV7 &b) {
    float *all[] = {b.tmp_a, b.tmp_b, b.qkv, b.resid1, b.ffn_buf};
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

// Enqueues one independent batch chunk `chunk_idx` (B_CHUNK sequences = ROWS_CHUNK rows)
// onto its dedicated non-blocking stream and cuBLAS handle.
static void enqueue_chunk_v7(int chunk_idx, AttentionKernel attention, cublasHandle_t cublas, cudaStream_t stream,
                             const Params &d, const GpuBuffersV7 &b) {
    // Disjoint per-chunk buffer slices (weights in `d` are read-only and shared).
    const std::size_t row_off = static_cast<std::size_t>(chunk_idx) * ROWS_CHUNK;
    const float *x_s = d.x + row_off * C;
    float *tmp_a_s = b.tmp_a + row_off * C;
    float *tmp_b_s = b.tmp_b + row_off * C;
    float *qkv_s = b.qkv + row_off * 3 * C;
    float *resid1_s = b.resid1 + row_off * C;
    float *ffn_buf_s = b.ffn_buf + row_off * FFN;

    // 1. LN1 (x_s -> tmp_a_s).
    {
        constexpr int block = 64;
        constexpr int grid = (ROWS_CHUNK + block - 1) / block;
        layernorm_kernel_v7<<<grid, block, 0, stream>>>(
            tmp_a_s, x_s, d.ln1_w, d.ln1_b, ROWS_CHUNK, C, EPS);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2. QKV GEMM for this batch chunk (tmp_a_s -> qkv_s [ROWS_CHUNK, 3*C]).
    linear_forward_cublas(cublas, qkv_s, tmp_a_s, d.qkv_w, ROWS_CHUNK, C, 3 * C);

    // 3. Strided causal self-attention over B_CHUNK sequences (qkv_s -> tmp_a_s).
    if (attention == AttentionKernel::Tiled) {
        attention_forward_v2(tmp_a_s, qkv_s, qkv_s + C, qkv_s + 2 * C, B_CHUNK, T, NH, HS, 3 * C, stream);
    } else {
        constexpr int total = B_CHUNK * NH * T;
        constexpr int block = 128;
        constexpr int grid = (total + block - 1) / block;
        attention_strided_qkv_kernel_v7<<<grid, block, 0, stream>>>(
            tmp_a_s, qkv_s, B_CHUNK, T, NH, HS);
        CUDA_CHECK(cudaGetLastError());
    }

    // 4. Output projection (tmp_a_s -> tmp_b_s).
    linear_forward_cublas(cublas, tmp_b_s, tmp_a_s, d.attn_proj_w, ROWS_CHUNK, C, C);

    // 5. Fused Residual 1 + LayerNorm 2: (x_s + tmp_b_s) -> resid1_s & tmp_a_s.
    {
        constexpr int block = 64;
        constexpr int grid = (ROWS_CHUNK + block - 1) / block;
        fused_residual_layernorm_kernel_v7<<<grid, block, 0, stream>>>(
            resid1_s, tmp_a_s, x_s, tmp_b_s, d.ln2_w, d.ln2_b, ROWS_CHUNK, C, EPS);
        CUDA_CHECK(cudaGetLastError());
    }

    // 6. FFN1 (tmp_a_s -> ffn_buf_s) and in-place vectorized GELU V2.
    linear_forward_cublas(cublas, ffn_buf_s, tmp_a_s, d.ffn1_w, ROWS_CHUNK, C, FFN);
    {
        constexpr int n = ROWS_CHUNK * FFN;
        constexpr int block = 256;
        constexpr int threads = (n + 3) / 4;
        constexpr int grid = (threads + block - 1) / block;
        gelu_v2_inplace_kernel_v7<<<grid, block, 0, stream>>>(ffn_buf_s, n);
        CUDA_CHECK(cudaGetLastError());
    }

    // 7. FFN2 (ffn_buf_s -> tmp_b_s) and Residual 2 (resid1_s + tmp_b_s -> tmp_a_s).
    linear_forward_cublas(cublas, tmp_b_s, ffn_buf_s, d.ffn2_w, ROWS_CHUNK, FFN, C);
    {
        constexpr int n = ROWS_CHUNK * C;
        constexpr int block = 256;
        constexpr int grid = (n + block - 1) / block;
        residual_kernel_v7<<<grid, block, 0, stream>>>(tmp_a_s, resid1_s, tmp_b_s, n);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void run_gpu_v7_batch_streams(int version, AttentionKernel attention, const Params &h, float *out) {
    (void)version; // V7 uses dedicated stream-aware kernels over batch chunks.
    if (T > MAX_T_V7) {
        std::cerr << "pipeline v7: T=" << T << " exceeds MAX_T_V7=" << MAX_T_V7 << std::endl;
        std::exit(1);
    }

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
    for (int s = 0; s < NUM_STREAMS; s++) enqueue_chunk_v7(s, attention, cublas[s], streams[s], d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed region: synchronize start and stop across all non-blocking streams via events
    // so elapsed time accurately spans the slowest stream across all GPU_REPS passes.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start, streams[0]));
    for (int s = 1; s < NUM_STREAMS; s++) {
        CUDA_CHECK(cudaStreamWaitEvent(streams[s], start, 0));
    }

    for (int i = 0; i < GPU_REPS; i++) {
        for (int s = 0; s < NUM_STREAMS; s++) {
            enqueue_chunk_v7(s, attention, cublas[s], streams[s], d, b);
        }
    }

    // Join all secondary streams back into streams[0] before recording `stop`.
    for (int s = 1; s < NUM_STREAMS; s++) {
        CUDA_CHECK(cudaEventRecord(ev_done[s], streams[s]));
        CUDA_CHECK(cudaStreamWaitEvent(streams[0], ev_done[s], 0));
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
