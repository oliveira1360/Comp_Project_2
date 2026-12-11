// Shared pipeline-specific CUDA kernels used across V3-V7:
//   1. fused_residual_layernorm_forward: fuses Residual 1 + LayerNorm 2 into a
//      single launch, saving one kernel launch and keeping resid1 hot in cache.
//   2. attention_strided_qkv_naive_forward: naive (V1-equivalent) causal
//      multi-head attention reading Q/K/V directly from an interleaved
//      [B * T, 3 * C] QKV buffer with row stride 3 * C (zero D2D copies).
//      (For AttentionKernel::Tiled, pipelines V5-V7 call attention_forward_v2
//      directly with ld = 3 * C.)
//
// Defining these kernels once here eliminates ~300 lines of duplication across
// pipeline_v3_fused.cu through pipeline_v7_batch_streams.cu while supporting
// both Stream 0 and explicit non-blocking streams / CUDA Graph capture.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <cuda_runtime.h>
#include "pipeline_common.h"

namespace {

constexpr int MAX_T_STRIDED = 256;

// Fused Residual Add + LayerNorm kernel (1 thread per row, matching the V1
// LayerNorm granularity for a fair pipeline-level fusion comparison):
//   resid_out[row, c] = a[row, c] + b[row, c]
//   ln_out[row, c]    = LayerNorm(resid_out[row, :]) * weight[c] + bias[c]
__global__ void fused_residual_layernorm_kernel(
    float *resid_out, float *ln_out,
    const float *a, const float *b,
    const float *weight, const float *bias,
    const int rows, const int channels, const float eps) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const int offset = row * channels;
        const float *a_row = a + offset;
        const float *b_row = b + offset;
        float *r_row = resid_out + offset;
        float *y_row = ln_out + offset;

        // Pass 1: fused residual addition and mean accumulation.
        // Persists r_row[c] to global memory because Residual 2 still needs resid1.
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

// Naive causal multi-head self-attention reading Q, K, V directly from the
// interleaved [B * T, 3 * C] QKV buffer without any intermediate copy.
// Row (b, t) starts at (b * T + t) * (3 * C), with:
//   Q slice at + 0 * C + h * HS
//   K slice at + 1 * C + h * HS
//   V slice at + 2 * C + h * HS
__global__ void attention_strided_qkv_naive_kernel(
    float *out, const float *qkv,
    const int batch, const int seq_len, const int num_heads, const int head_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * num_heads * seq_len) return;

    const int t = idx % seq_len;
    const int h = (idx / seq_len) % num_heads;
    const int b = idx / (seq_len * num_heads);

    const std::size_t channels = static_cast<std::size_t>(num_heads) * head_size;
    const std::size_t qkv_stride = 3 * channels;
    const std::size_t head_off = static_cast<std::size_t>(h) * head_size;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_size));

    // Query vector for (b, h, t) in the Q slice (+ 0 * channels).
    const float *qt = qkv + (static_cast<std::size_t>(b) * seq_len + t) * qkv_stride + head_off;

    // 1. Causal scaled dot-product scores[0..t] and running row maximum.
    float scores[MAX_T_STRIDED];
    float max_score = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        // Key vector for (b, h, t2) in the K slice (+ 1 * channels).
        const float *kt2 = qkv + (static_cast<std::size_t>(b) * seq_len + t2) * qkv_stride
                               + channels + head_off;
        float dot = 0.0f;
        for (int s = 0; s < head_size; s++) dot += qt[s] * kt2[s];
        dot *= scale;
        scores[t2] = dot;
        if (dot > max_score) max_score = dot;
    }

    // 2. Numerically-stable causal softmax over scores[0..t].
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float e = expf(scores[t2] - max_score);
        scores[t2] = e;
        sum += e;
    }
    const float inv_sum = 1.0f / sum;
    for (int t2 = 0; t2 <= t; t2++) scores[t2] *= inv_sum;

    // 3. Weighted sum of Value vectors into contiguous [B, T, C] output.
    float *ot = out + (static_cast<std::size_t>(b) * seq_len + t) * channels + head_off;
    for (int s = 0; s < head_size; s++) ot[s] = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        // Value vector for (b, h, t2) in the V slice (+ 2 * channels).
        const float *vt2 = qkv + (static_cast<std::size_t>(b) * seq_len + t2) * qkv_stride
                               + 2 * channels + head_off;
        const float w = scores[t2];
        for (int s = 0; s < head_size; s++) ot[s] += w * vt2[s];
    }
}

} // namespace

void fused_residual_layernorm_forward(float *resid_out, float *ln_out,
                                      const float *a, const float *b,
                                      const float *weight, const float *bias,
                                      const int rows, const int channels, const float eps,
                                      const int block_size, cudaStream_t stream) {
    const int grid = (rows + block_size - 1) / block_size;
    fused_residual_layernorm_kernel<<<grid, block_size, 0, stream>>>(
        resid_out, ln_out, a, b, weight, bias, rows, channels, eps);
    CUDA_CHECK(cudaGetLastError());
}

void attention_strided_qkv_naive_forward(float *out, const float *qkv,
                                         const int batch, const int seq_len,
                                         const int num_heads, const int head_size,
                                         cudaStream_t stream) {
    if (seq_len > MAX_T_STRIDED) {
        std::cerr << "attention_strided_qkv_naive_forward: T=" << seq_len
                  << " exceeds MAX_T_STRIDED=" << MAX_T_STRIDED << std::endl;
        std::exit(1);
    }
    const int total = batch * num_heads * seq_len;
    constexpr int block = 128;
    const int grid = (total + block - 1) / block;
    attention_strided_qkv_naive_kernel<<<grid, block, 0, stream>>>(
        out, qkv, batch, seq_len, num_heads, head_size);
    CUDA_CHECK(cudaGetLastError());
}
