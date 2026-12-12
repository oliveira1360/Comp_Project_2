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
#include "launch_config.h"
#include "pipeline_common.h"

namespace {

constexpr int MAX_T_STRIDED = 256;
constexpr int FUSED_MAX_VEC = 2; // 2 float4/lane * 32 lanes * 4 floats = up to C=256

__device__ __forceinline__ float fused_warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Fused Residual Add + LayerNorm kernel (1 warp/row + 128-bit float4 + register cache):
//   resid_out[row, c] = a[row, c] + b[row, c]
//   ln_out[row, c]    = LayerNorm(resid_out[row, :]) * weight[c] + bias[c]
// Reads a and b once, writes resid_out once, keeps r = a + b in registers for
// mean/variance/normalize (zero re-reads), and writes ln_out once via float4.
__global__ void fused_residual_layernorm_kernel(
    float *resid_out, float *ln_out,
    const float *a, const float *b,
    const float *__restrict__ weight, const float *__restrict__ bias,
    const int rows, const int channels, const float eps) {
    const int warps_per_block = blockDim.x / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * warps_per_block + warp_id;
    if (row >= rows) return; // warp-uniform exit

    const int n4 = channels / 4;
    const std::size_t row_off4 = static_cast<std::size_t>(row) * n4;
    const float4 *a4 = reinterpret_cast<const float4 *>(a) + row_off4;
    const float4 *b4 = reinterpret_cast<const float4 *>(b) + row_off4;
    float4 *r4 = reinterpret_cast<float4 *>(resid_out) + row_off4;
    float4 *y4 = reinterpret_cast<float4 *>(ln_out) + row_off4;
    const float4 *w4 = reinterpret_cast<const float4 *>(weight);
    const float4 *bias4 = reinterpret_cast<const float4 *>(bias);
    const float inv_C = 1.0f / static_cast<float>(channels);

    // Pass 1: fused a + b -> resid_out (float4), cache in registers, accumulate sum.
    float4 vals[FUSED_MAX_VEC];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < FUSED_MAX_VEC; k++) {
        const int idx4 = lane + k * 32;
        if (idx4 < n4) {
            const float4 va = a4[idx4];
            const float4 vb = b4[idx4];
            const float4 vr = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
            r4[idx4] = vr;
            vals[k] = vr;
            sum += vr.x + vr.y + vr.z + vr.w;
        }
    }
    const float mean = fused_warp_reduce_sum(sum) * inv_C;

    // Pass 2: variance directly from registers (zero global/L2 loads).
    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < FUSED_MAX_VEC; k++) {
        if (lane + k * 32 < n4) {
            const float4 vr = vals[k];
            const float dx = vr.x - mean;
            const float dy = vr.y - mean;
            const float dz = vr.z - mean;
            const float dw = vr.w - mean;
            var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
        }
    }
    const float rstd = rsqrtf(fused_warp_reduce_sum(var_sum) * inv_C + eps);

    // Pass 3: normalize from registers and write ln_out via float4.
    #pragma unroll
    for (int k = 0; k < FUSED_MAX_VEC; k++) {
        const int idx4 = lane + k * 32;
        if (idx4 < n4) {
            const float4 vr = vals[k];
            const float4 vw = w4[idx4];
            const float4 vbias = bias4[idx4];
            y4[idx4] = make_float4(
                (vr.x - mean) * rstd * vw.x + vbias.x,
                (vr.y - mean) * rstd * vw.y + vbias.y,
                (vr.z - mean) * rstd * vw.z + vbias.z,
                (vr.w - mean) * rstd * vw.w + vbias.w);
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
                                      cudaStream_t stream) {
    if (rows <= 0 || channels <= 0) return;
    const bool aligned16 =
        is_float4_aligned(resid_out) && is_float4_aligned(ln_out) &&
        is_float4_aligned(a) && is_float4_aligned(b) &&
        is_float4_aligned(weight) && is_float4_aligned(bias);
    if (channels % 4 != 0 || channels > FUSED_MAX_VEC * 32 * 4 || !aligned16) {
        std::cerr << "fused_residual_layernorm_forward: requires aligned16 and C%4==0, C<="
                  << (FUSED_MAX_VEC * 32 * 4) << " (got C=" << channels << ")" << std::endl;
        std::exit(1);
    }

    static const int max_block = occupancy_block_size(fused_residual_layernorm_kernel);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, rows * kWarpSize, sm_count);
    const int warps_per_block = block / kWarpSize;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    fused_residual_layernorm_kernel<<<grid, block, 0, stream>>>(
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
    if (total <= 0) return;
    static const int max_block = occupancy_block_size(attention_strided_qkv_naive_kernel);
    static const int sm_count = device_sm_count();
    const int block = block_size_for_grid(max_block, total, sm_count);
    const int grid = (total + block - 1) / block;
    attention_strided_qkv_naive_kernel<<<grid, block, 0, stream>>>(
        out, qkv, batch, seq_len, num_heads, head_size);
    CUDA_CHECK(cudaGetLastError());
}
