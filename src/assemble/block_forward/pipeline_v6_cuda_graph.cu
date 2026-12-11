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
#include <cuda_runtime.h>
#include "linear_forward.h"
#include "project.h"
#include "pipeline_common.h"

namespace {

// 5 intermediate device buffers (~10 MB total, identical to V5).
struct GpuBuffersV6 {
    float *tmp_a;    // [ROWS, C]   (1 MB) ping-pong scratch + final output
    float *tmp_b;    // [ROWS, C]   (1 MB) ping-pong scratch
    float *qkv;      // [ROWS, 3*C] (3 MB) interleaved [Q | K | V] per row
    float *resid1;   // [ROWS, C]   (1 MB) kept alive from Res1 until Res2
    float *ffn_buf;  // [ROWS, FFN] (4 MB) shared by FFN1 and in-place GELU
};

GpuBuffersV6 make_gpu_buffers_v6() {
    GpuBuffersV6 b{
        device_alloc(ROWS * C),      // tmp_a
        device_alloc(ROWS * C),      // tmp_b
        device_alloc(ROWS * 3 * C),  // qkv
        device_alloc(ROWS * C),      // resid1
        device_alloc(ROWS * FFN)     // ffn_buf
    };
    return b;
}

void free_gpu_buffers_v6(const GpuBuffersV6 &b) {
    float *all[] = {b.tmp_a, b.tmp_b, b.qkv, b.resid1, b.ffn_buf};
    for (float *p : all) CUDA_CHECK(cudaFree(p));
}

// Enqueues all 9 forward-pass operations onto `stream` (used both for the
// pre-capture warm-up and inside cudaStreamBeginCapture/EndCapture).
void enqueue_v6_ops(int version, AttentionKernel attention,
                           cublasHandle_t cublas, cudaStream_t stream,
                           const Params &d, const GpuBuffersV6 &b) {
    // 1. LN1 (d.x -> b.tmp_a) and single large QKV GEMM on `stream` (b.tmp_a -> b.qkv [ROWS, 3*C]).
    layernorm_forward(version, b.tmp_a, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS, stream);
    linear_forward_cublas(cublas, b.qkv, b.tmp_a, d.qkv_w, ROWS, C, 3 * C);

    // 2. Strided causal self-attention on `stream` (b.qkv -> b.tmp_a).
    if (attention == AttentionKernel::Tiled) {
        attention_forward_v2(b.tmp_a, b.qkv, b.qkv + C, b.qkv + 2 * C, B, T, NH, HS, 3 * C, stream);
    } else {
        attention_strided_qkv_naive_forward(b.tmp_a, b.qkv, B, T, NH, HS, stream);
    }

    // 3. Output projection on `stream` (b.tmp_a -> b.tmp_b).
    linear_forward_cublas(cublas, b.tmp_b, b.tmp_a, d.attn_proj_w, ROWS, C, C);

    // 4. Fused Residual 1 + LayerNorm 2 on `stream` -> b.resid1 & b.tmp_a.
    constexpr int fused_block = 64;
    fused_residual_layernorm_forward(
        b.resid1, b.tmp_a, d.x, b.tmp_b, d.ln2_w, d.ln2_b,
        ROWS, C, EPS, fused_block, stream);

    // 5. FFN1 -> in-place GELU V2 (float4) -> FFN2 -> Residual 2 (final output in b.tmp_a).
    linear_forward_cublas(cublas, b.ffn_buf, b.tmp_a, d.ffn1_w, ROWS, C, FFN);
    gelu_forward(2, b.ffn_buf, b.ffn_buf, ROWS * FFN, stream);
    linear_forward_cublas(cublas, b.tmp_b, b.ffn_buf, d.ffn2_w, ROWS, FFN, C);
    residual_forward(residual_version_for(version), b.tmp_a, b.resid1, b.tmp_b, ROWS * C, stream);
}

} // namespace

void run_gpu_v6_cuda_graph(int version, AttentionKernel attention, const Params &h, float *out) {
    // Untimed setup: copy inputs/weights, allocate 5 buffers, create non-blocking mainStream.
    Params d = copy_params_to_device(h);
    GpuBuffersV6 b = make_gpu_buffers_v6();

    cudaStream_t main_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking));

    cublasHandle_t cublas;
    PIPELINE_CUBLAS_CHECK(cublasCreate(&cublas));
    PIPELINE_CUBLAS_CHECK(cublasSetStream(cublas, main_stream));

    // Step 1 (untimed warm-up BEFORE capture): ensures cuBLAS completes any lazy
    // internal allocation and occupancy block-size queries finish outside capture.
    enqueue_v6_ops(version, attention, cublas, main_stream, d, b);
    CUDA_CHECK(cudaStreamSynchronize(main_stream));

    // Step 2 (capture once): record the entire 9-op forward pass into a CUDA Graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeGlobal));
    enqueue_v6_ops(version, attention, cublas, main_stream, d, b);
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
