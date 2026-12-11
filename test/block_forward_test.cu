// Google Test suite for end-to-end validation of all GPU pipeline versions
// (V0..V7) in src/assemble/block_forward/ against the CPU reference chain.
//
// Each test case is self-contained (fixed seed 1234) so individual versions
// can be run in isolation via --gtest_filter='*V2*'.

#include <algorithm>
#include <cstdlib>
#include <gtest/gtest.h>

#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"
#include "block_forward/pipeline_common.h"

namespace {

// End-to-end tolerance matching src/assemble/block_forward.cu (FP32 error
// compounds slightly across the ~11 chained transformer operations).
static constexpr float PIPELINE_TOL = 2e-2f;

// Function pointer type matching run_gpu_v0_base .. run_gpu_v7_batch_streams.
using PipelineFn = void (*)(int, AttentionKernel, const Params &, float *);

// Allocate and fill synthetic host input and weights with the same ranges used
// by src/assemble/block_forward.cu.
static Params make_host_params_test() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

// Release all host buffers allocated by make_host_params_test().
static void free_host_params_test(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// Sequential CPU reference chain matching src/assemble/block_forward.cu.
// Used as the numerical oracle for all GPU pipeline versions.
static void cpu_forward_test(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    // Sub-block 1: LayerNorm -> QKV projection -> split Q/K/V -> Attention -> Output proj -> Residual 1.
    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);

    // Sub-block 2: LayerNorm -> FFN1 -> GELU -> FFN2 -> Residual 2.
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    // Free all intermediate CPU buffers.
    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p : all) std::free(p);
}

/**
 * Runs one pipeline version against the CPU reference oracle and asserts
 * numerical equivalence via check_tensor().
 *
 * @param fn             pipeline entry point (run_gpu_v0_base .. run_gpu_v7_batch_streams)
 * @param kernel_version version passed to the non-attention kernels
 * @param attention      attention kernel used inside the pipeline
 * @param label          name printed by check_tensor()
 */
static void run_pipeline_test(PipelineFn fn, int kernel_version, AttentionKernel attention, const char *label) {
    // Use the exact same fixed seed as block_forward.cu for reproducible inputs.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params_test();

    // Allocate host buffers for GPU output and CPU reference output.
    float *h_gpu_out = host_alloc(ROWS * C);
    float *h_ref_out = host_alloc(ROWS * C);

    // Execute selected GPU pipeline version (also prints ms/forward pass).
    fn(kernel_version, attention, h, h_gpu_out);

    // Compute CPU oracle output and verify within end-to-end tolerance.
    cpu_forward_test(h, h_ref_out);
    EXPECT_TRUE(check_tensor(h_gpu_out, h_ref_out, ROWS * C, PIPELINE_TOL, label));

    // Free all host allocations.
    std::free(h_gpu_out);
    std::free(h_ref_out);
    free_host_params_test(h);
}

} // namespace

// V0: sequential Stream 0 baseline.
TEST(BlockForward, V0_Base) {
    run_pipeline_test(run_gpu_v0_base, 1, AttentionKernel::Naive, "block_forward V0 (base)");
}

// V1: async D2D Q/K/V split across 3 non-blocking streams with events.
TEST(BlockForward, V1_AsyncCopy) {
    run_pipeline_test(run_gpu_v1_async_copy, 1, AttentionKernel::Naive, "block_forward V1 (async_copy)");
}

// V2: 3 concurrent Q/K/V cuBLAS GEMMs (zero D2D copies, no b.qkv).
TEST(BlockForward, V2_QkvStreams) {
    run_pipeline_test(run_gpu_v2_qkv_streams, 1, AttentionKernel::Naive, "block_forward V2 (qkv_streams)");
}

// V3: V2 + fused Res1+LN2 kernel + in-place GELU (no b.gelu_out).
TEST(BlockForward, V3_Fused) {
    run_pipeline_test(run_gpu_v3_fused, 1, AttentionKernel::Naive, "block_forward V3 (fused)");
}

// V4: V3 + aggressive ping-pong buffer reuse (~10 MB) + vectorized GELU V2.
TEST(BlockForward, V4_MemReuse) {
    run_pipeline_test(run_gpu_v4_mem_reuse, 1, AttentionKernel::Naive, "block_forward V4 (mem_reuse)");
}

// V5: single large QKV GEMM + strided attention (0 copies, 5 buffers ~10 MB).
TEST(BlockForward, V5_StridedQkv) {
    run_pipeline_test(run_gpu_v5_strided_qkv, 1, AttentionKernel::Naive, "block_forward V5 (strided_qkv)");
}

// V6: V5 captured into a CUDA Graph on a non-blocking stream (1 CPU launch/pass).
TEST(BlockForward, V6_CudaGraph) {
    run_pipeline_test(run_gpu_v6_cuda_graph, 1, AttentionKernel::Naive, "block_forward V6 (cuda_graph)");
}

// V7: batch pipelining splitting B=8 into 2 non-blocking streams of B=4.
TEST(BlockForward, V7_BatchStreams) {
    run_pipeline_test(run_gpu_v7_batch_streams, 1, AttentionKernel::Naive, "block_forward V7 (batch_streams)");
}

// ---------------------------------------------------------------------------
// Same eight pipelines with the shared-memory tiled attention kernel
// (AttentionKernel::Tiled). Scenario: identical inputs and tolerance as the
// tests above, so any difference in the output can only come from the
// attention kernel. V0-V4 call it through attention_forward() on separate
// Q/K/V buffers; V5-V7 call attention_forward_v2() directly on the interleaved
// QKV buffer (row stride 3*C), V6 inside a CUDA Graph capture and V7 on two
// concurrent streams over half of the batch each.
// ---------------------------------------------------------------------------

TEST(BlockForward, V0_Base_AttnV2) {
    run_pipeline_test(run_gpu_v0_base, 1, AttentionKernel::Tiled, "block_forward V0 (base) + attn V2");
}

TEST(BlockForward, V1_AsyncCopy_AttnV2) {
    run_pipeline_test(run_gpu_v1_async_copy, 1, AttentionKernel::Tiled, "block_forward V1 (async_copy) + attn V2");
}

TEST(BlockForward, V2_QkvStreams_AttnV2) {
    run_pipeline_test(run_gpu_v2_qkv_streams, 1, AttentionKernel::Tiled, "block_forward V2 (qkv_streams) + attn V2");
}

TEST(BlockForward, V3_Fused_AttnV2) {
    run_pipeline_test(run_gpu_v3_fused, 1, AttentionKernel::Tiled, "block_forward V3 (fused) + attn V2");
}

TEST(BlockForward, V4_MemReuse_AttnV2) {
    run_pipeline_test(run_gpu_v4_mem_reuse, 1, AttentionKernel::Tiled, "block_forward V4 (mem_reuse) + attn V2");
}

TEST(BlockForward, V5_StridedQkv_AttnV2) {
    run_pipeline_test(run_gpu_v5_strided_qkv, 1, AttentionKernel::Tiled, "block_forward V5 (strided_qkv) + attn V2");
}

TEST(BlockForward, V6_CudaGraph_AttnV2) {
    run_pipeline_test(run_gpu_v6_cuda_graph, 1, AttentionKernel::Tiled, "block_forward V6 (cuda_graph) + attn V2");
}

TEST(BlockForward, V7_BatchStreams_AttnV2) {
    run_pipeline_test(run_gpu_v7_batch_streams, 1, AttentionKernel::Tiled, "block_forward V7 (batch_streams) + attn V2");
}

// ---------------------------------------------------------------------------
// Same eight pipelines with our best kernels per op (kernel_version = 3:
// LayerNorm V3 float4 + Fused Res1+LN2 float4 + GELU V2 + Residual V2 + Attn V2).
// ---------------------------------------------------------------------------

TEST(BlockForward, V0_Base_BestKernels) {
    run_pipeline_test(run_gpu_v0_base, 3, AttentionKernel::Tiled, "block_forward V0 (base) + best kernels");
}

TEST(BlockForward, V1_AsyncCopy_BestKernels) {
    run_pipeline_test(run_gpu_v1_async_copy, 3, AttentionKernel::Tiled, "block_forward V1 (async_copy) + best kernels");
}

TEST(BlockForward, V2_QkvStreams_BestKernels) {
    run_pipeline_test(run_gpu_v2_qkv_streams, 3, AttentionKernel::Tiled, "block_forward V2 (qkv_streams) + best kernels");
}

TEST(BlockForward, V3_Fused_BestKernels) {
    run_pipeline_test(run_gpu_v3_fused, 3, AttentionKernel::Tiled, "block_forward V3 (fused) + best kernels");
}

TEST(BlockForward, V4_MemReuse_BestKernels) {
    run_pipeline_test(run_gpu_v4_mem_reuse, 3, AttentionKernel::Tiled, "block_forward V4 (mem_reuse) + best kernels");
}

TEST(BlockForward, V5_StridedQkv_BestKernels) {
    run_pipeline_test(run_gpu_v5_strided_qkv, 3, AttentionKernel::Tiled, "block_forward V5 (strided_qkv) + best kernels");
}

TEST(BlockForward, V6_CudaGraph_BestKernels) {
    run_pipeline_test(run_gpu_v6_cuda_graph, 3, AttentionKernel::Tiled, "block_forward V6 (cuda_graph) + best kernels");
}

TEST(BlockForward, V7_BatchStreams_BestKernels) {
    run_pipeline_test(run_gpu_v7_batch_streams, 3, AttentionKernel::Tiled, "block_forward V7 (batch_streams) + best kernels");
}
