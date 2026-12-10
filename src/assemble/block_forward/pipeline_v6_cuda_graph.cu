// Pipeline V6 (CUDA Graphs — Eliminating CPU Kernel Launch Overhead):
// runs the EXACT same 9-step computational pipeline and 5 ping-pong buffers
// as V5, wrapped in a CUDA Graph (Compar-Lec10-12.pdf, p. 30):
//
//   1. All kernels and cuBLAS GEMMs run on an explicit non-blocking `mainStream`
//      (required by cudaStreamBeginCapture, which forbids Stream 0 launches).
//   2. One untimed warm-up pass executes BEFORE capture so cuBLAS finishes any
//      one-off lazy workspace allocation outside stream capture.
//   3. The entire 9-op forward pass is captured once into a cudaGraph_t and
//      instantiated into a cudaGraphExec_t (using the 5-argument API compatible
//      with both CUDA 11.x and CUDA 12.x).
//   4. Inside the timed loop, the CPU issues ONE cudaGraphLaunch() per pass
//      instead of 9 separate CUDA API calls.
//
// Comparing V5 vs. V6 directly isolates the pure benefit of CUDA Graphs!

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

static constexpr int MAX_T_V6 = 256;

// 5 intermediate device buffers (~10 MB total, identical to V5).
struct GpuBuffersV6 {
    float *tmp_a;    // [ROWS, C]   (1 MB) ping-pong scratch + final output
    float *tmp_b;    // [ROWS, C]   (1 MB) ping-pong scratch
    float *qkv;      // [ROWS, 3*C] (3 MB) interleaved [Q | K | V] per row
    float *resid1;   // [ROWS, C]   (1 MB) kept alive from Res1 until Res2
    float *ffn_buf;  // [ROWS, FFN] (4 MB) shared by FFN1 and in-place GELU
};

// Stream-capturable LayerNorm kernel (launched on mainStream, never Stream 0).
__global__ static void layernorm_kernel_v6(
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

// Stream-capturable strided causal attention reading Q/K/V directly from b.qkv.
__global__ static void attention_strided_qkv_kernel_v6(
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

    float scores[MAX_T_V6];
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

// Stream-capturable fused Residual 1 + LayerNorm 2 kernel.
__global__ static void fused_residual_layernorm_kernel_v6(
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

__device__ static float gelu_eval_v6(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Stream-capturable vectorized float4 in-place GELU kernel (matches gelu_forward V2).
__global__ static void gelu_v2_inplace_kernel_v6(float *data, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n / 4;
    if (i < n4) {
        const float4 x = reinterpret_cast<const float4*>(data)[i];
        float4 y;
        y.x = gelu_eval_v6(x.x);
        y.y = gelu_eval_v6(x.y);
        y.z = gelu_eval_v6(x.z);
        y.w = gelu_eval_v6(x.w);
        reinterpret_cast<float4*>(data)[i] = y;
    }
    const int tail = n4 * 4 + i;
    if (i < n % 4) data[tail] = gelu_eval_v6(data[tail]);
}

// Stream-capturable element-wise residual addition kernel.
__global__ static void residual_kernel_v6(float *out, const float *a, const float *b, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

static GpuBuffersV6 make_gpu_buffers_v6() {
    GpuBuffersV6 b{
        device_alloc(ROWS * C),      // tmp_a
        device_alloc(ROWS * C),      // tmp_b
        device_alloc(ROWS * 3 * C),  // qkv
        device_alloc(ROWS * C),      // resid1
        device_alloc(ROWS * FFN)     // ffn_buf
    };
    return b;
}

static void free_gpu_buffers_v6(const GpuBuffersV6 &b) {
    float *all[] = {b.tmp_a, b.tmp_b, b.qkv, b.resid1, b.ffn_buf};
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

// Enqueues all 9 forward-pass operations onto `stream` (used both for the
// pre-capture warm-up and inside cudaStreamBeginCapture/EndCapture).
static void enqueue_v6_ops(AttentionKernel attention, cublasHandle_t cublas, cudaStream_t stream,
                           const Params &d, const GpuBuffersV6 &b) {
    // 1. LN1 (d.x -> b.tmp_a).
    {
        constexpr int block = 128;
        constexpr int grid = (ROWS + block - 1) / block;
        layernorm_kernel_v6<<<grid, block, 0, stream>>>(
            b.tmp_a, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2. Single large QKV GEMM on `stream` (b.tmp_a -> b.qkv [ROWS, 3*C]).
    linear_forward_cublas(cublas, b.qkv, b.tmp_a, d.qkv_w, ROWS, C, 3 * C);

    // 3. Strided causal self-attention on `stream` (b.qkv -> b.tmp_a).
    if (attention == AttentionKernel::Tiled) {
        attention_forward_v2(b.tmp_a, b.qkv, b.qkv + C, b.qkv + 2 * C, B, T, NH, HS, 3 * C, stream);
    } else {
        constexpr int total = B * NH * T;
        constexpr int block = 128;
        constexpr int grid = (total + block - 1) / block;
        attention_strided_qkv_kernel_v6<<<grid, block, 0, stream>>>(
            b.tmp_a, b.qkv, B, T, NH, HS);
        CUDA_CHECK(cudaGetLastError());
    }

    // 4. Output projection on `stream` (b.tmp_a -> b.tmp_b).
    linear_forward_cublas(cublas, b.tmp_b, b.tmp_a, d.attn_proj_w, ROWS, C, C);

    // 5. Fused Residual 1 + LayerNorm 2 on `stream` -> b.resid1 & b.tmp_a.
    {
        constexpr int block = 64;
        constexpr int grid = (ROWS + block - 1) / block;
        fused_residual_layernorm_kernel_v6<<<grid, block, 0, stream>>>(
            b.resid1, b.tmp_a, d.x, b.tmp_b, d.ln2_w, d.ln2_b, ROWS, C, EPS);
        CUDA_CHECK(cudaGetLastError());
    }

    // 6. FFN1 on `stream` (b.tmp_a -> b.ffn_buf).
    linear_forward_cublas(cublas, b.ffn_buf, b.tmp_a, d.ffn1_w, ROWS, C, FFN);

    // 7. Vectorized float4 in-place GELU on `stream`.
    {
        constexpr int n = ROWS * FFN;
        constexpr int block = 256;
        constexpr int threads = (n + 3) / 4;
        constexpr int grid = (threads + block - 1) / block;
        gelu_v2_inplace_kernel_v6<<<grid, block, 0, stream>>>(b.ffn_buf, n);
        CUDA_CHECK(cudaGetLastError());
    }

    // 8. FFN2 on `stream` (b.ffn_buf -> b.tmp_b).
    linear_forward_cublas(cublas, b.tmp_b, b.ffn_buf, d.ffn2_w, ROWS, FFN, C);

    // 9. Residual 2 on `stream` (b.resid1 + b.tmp_b -> b.tmp_a).
    {
        constexpr int n = ROWS * C;
        constexpr int block = 256;
        constexpr int grid = (n + block - 1) / block;
        residual_kernel_v6<<<grid, block, 0, stream>>>(b.tmp_a, b.resid1, b.tmp_b, n);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void run_gpu_v6_cuda_graph(int version, AttentionKernel attention, const Params &h, float *out) {
    (void)version; // V6 uses its dedicated stream-capturable kernels (matches V5 ops).
    if (T > MAX_T_V6) {
        std::cerr << "pipeline v6: T=" << T << " exceeds MAX_T_V6=" << MAX_T_V6 << std::endl;
        std::exit(1);
    }

    // Untimed setup: copy inputs/weights, allocate 5 buffers, create non-blocking mainStream.
    Params d = copy_params_to_device(h);
    GpuBuffersV6 b = make_gpu_buffers_v6();

    cudaStream_t main_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking));

    cublasHandle_t cublas;
    PIPELINE_CUBLAS_CHECK(cublasCreate(&cublas));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(cublas, main_stream));

    // Step 1 (untimed warm-up BEFORE capture): ensures cuBLAS completes any lazy
    // internal allocation outside cudaStreamBeginCapture (forbidden during capture).
    enqueue_v6_ops(attention, cublas, main_stream, d, b);
    CUDA_CHECK(cudaStreamSynchronize(main_stream));

    // Step 2 (capture once): record the entire 9-op forward pass into a CUDA Graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeGlobal));
    enqueue_v6_ops(attention, cublas, main_stream, d, b);
    CUDA_CHECK(cudaStreamEndCapture(main_stream, &graph));
    // 5-argument signature works identically on CUDA 11.x and CUDA 12.x toolkits.
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Step 3 (timed replay): 1 CPU cudaGraphLaunch() per pass on main_stream.
    // Events are recorded on main_stream (not Stream 0!) because main_stream is non-blocking.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, main_stream));
    for (int i = 0; i < GPU_REPS; i++) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, main_stream));
    }
    CUDA_CHECK(cudaEventRecord(stop, main_stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("GPU (kernel v%d, attn v%d, pipeline v6-cuda_graph): %.4f ms/forward pass (avg over %d)\n",
           version, static_cast<int>(attention), ms / GPU_REPS, GPU_REPS);

    // Copy final output (b.tmp_a) back to host for CPU reference validation.
    CUDA_CHECK(cudaMemcpy(out, b.tmp_a, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    // Clean up CUDA Graph, events, cuBLAS, stream, and VRAM buffers.
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    PIPELINE_CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaStreamDestroy(main_stream));
    free_gpu_buffers_v6(b);
    free_device_params(d);
}
