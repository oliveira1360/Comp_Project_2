// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "launch_config.h"

#define MAX_T 256

__global__ static void attention_forward_kernel(float* out, const float* q, const float* k, const float* v, int B, int T, int NH, int HS) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T) return;
    
    const int t = idx % T;
    const int h = (idx / T) % NH;
    const int b = idx / (T * NH);

    const int C = NH * HS;
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));

    const float* qt = q + (static_cast<size_t>(b) * T + t) * C + static_cast<size_t>(h) * HS;

    float scores[MAX_T];

    float max_score = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* kt2 = k + (static_cast<size_t>(b) * T + t2) * C + static_cast<size_t>(h) * HS;
        float dot = 0.0f;
        for (int s = 0; s < HS; s++) dot += qt[s] * kt2[s];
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

    for (int t2 = 0; t2 <= t; t2++) scores[t2] /= sum;

    float* ot = out + (static_cast<size_t>(b) * T + t) * C + static_cast<size_t>(h) * HS;
    for (int s = 0; s < HS; s++) ot[s] = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* vt2 = v + (static_cast<size_t>(b) * T + t2) * C + static_cast<size_t>(h) * HS;
        const float w = scores[t2];
        for (int s = 0; s < HS; s++) ot[s] += w * vt2[s];
    }
}


// ---------------------------------------------------------------------------
// V2: shared-memory tiling + one warp per query + online softmax.
//
// Grid:  (ceil(T / V2_TQ), NH, B)  -> one block per group of V2_TQ queries of one (b, h).
// Block: V2_TQ warps               -> warp w handles query t = blockIdx.x * V2_TQ + w.
//
// The block walks over the keys in tiles of V2_TK (= 32, one key per lane).
// Each K/V tile is loaded ONCE from global memory into shared memory and then
// reused by all V2_TQ queries of the block (V1 re-reads K and V from global
// memory for every single query).
//
// Inside a tile, lane j computes the score of key (k0 + j); the warp then
// updates a running max / running sum ("online softmax"), so no scores[T]
// array is needed and K/V are read only once per tile. Each lane owns
// HS / 32 output dimensions (s = lane, lane + 32, ...).
//
// `ld` is the row stride (in floats) of q, k and v: C for separate [B, T, C]
// buffers, 3 * C when they are slices of one interleaved [B, T, 3C] QKV buffer
// (pipelines V5-V7). `out` is always a contiguous [B, T, C] tensor.
// ---------------------------------------------------------------------------
constexpr int V2_TQ = 8;      // queries (= warps) per block
constexpr int V2_TK = 32;     // keys per shared-memory tile (one per lane)
constexpr int V2_MAX_HS = 128;

__global__ static void attention_forward_kernel_v2(float* out, const float* q, const float* k, const float* v,
                                                   int B, int T, int NH, int HS, int ld) {
    extern __shared__ float smem[];
    const int ks = HS + 1;                 // +1 padding: lanes read different K rows -> no bank conflicts
    float* sK = smem;                      // [V2_TK][HS + 1]
    float* sV = sK + V2_TK * ks;           // [V2_TK][HS + 1]
    float* sQ = sV + V2_TK * ks;           // [V2_TQ][HS]

    const int b = blockIdx.z;
    const int h = blockIdx.y;
    const int q0 = blockIdx.x * V2_TQ;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int t = q0 + warp;               // this warp's query
    const int C = NH * HS;                 // row stride of `out`
    const int nd = HS / 32;                // output dims per lane
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));

    const size_t head_off = static_cast<size_t>(h) * HS;

    // Load the block's queries into shared memory (coalesced).
    for (int i = threadIdx.x; i < V2_TQ * HS; i += blockDim.x) {
        const int row = i / HS, col = i % HS;
        const int tq = q0 + row;
        sQ[i] = (tq < T) ? q[(static_cast<size_t>(b) * T + tq) * ld + head_off + col] : 0.0f;
    }

    float m = -INFINITY;                   // running max of the scores
    float l = 0.0f;                        // running sum of exp(score - m)
    float acc[V2_MAX_HS / 32] = {0.0f};    // running weighted sum of V (this lane's dims)

    // Causal: the last query of the block only needs keys 0 .. last_key.
    const int last_key = min(q0 + V2_TQ - 1, T - 1);

    for (int k0 = 0; k0 <= last_key; k0 += V2_TK) {
        __syncthreads();                   // previous tile no longer in use
        for (int i = threadIdx.x; i < V2_TK * HS; i += blockDim.x) {
            const int row = i / HS, col = i % HS;
            const int key = k0 + row;
            const size_t g = (static_cast<size_t>(b) * T + key) * ld + head_off + col;
            sK[row * ks + col] = (key < T) ? k[g] : 0.0f;
            sV[row * ks + col] = (key < T) ? v[g] : 0.0f;
        }
        __syncthreads();

        if (t >= T || k0 > t) continue;    // warp-uniform: nothing to do for this query in this tile

        // 1. Score of key (k0 + lane).
        const int key = k0 + lane;
        float score = -INFINITY;
        if (key <= t) {
            float dot = 0.0f;
            for (int s = 0; s < HS; s++) dot += sQ[warp * HS + s] * sK[lane * ks + s];
            score = dot * scale;
        }

        // 2. Online softmax update.
        float tile_max = score;
        for (int off = 16; off > 0; off >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, off));
        const float m_new = fmaxf(m, tile_max);
        const float corr = expf(m - m_new);            // rescales what was accumulated so far
        const float p = (key <= t) ? expf(score - m_new) : 0.0f;
        float p_sum = p;
        for (int off = 16; off > 0; off >>= 1) p_sum += __shfl_xor_sync(0xffffffff, p_sum, off);
        l = l * corr + p_sum;
        for (int i = 0; i < nd; i++) acc[i] *= corr;

        // 3. acc += p_j * V[j] for every valid key j of the tile.
        const int n_valid = min(V2_TK, t - k0 + 1);
        for (int j = 0; j < n_valid; j++) {
            const float pj = __shfl_sync(0xffffffff, p, j);
            for (int i = 0; i < nd; i++) acc[i] += pj * sV[j * ks + lane + 32 * i];
        }
        m = m_new;
    }

    if (t < T) {
        float* ot = out + (static_cast<size_t>(b) * T + t) * C + head_off;
        for (int i = 0; i < nd; i++) ot[lane + 32 * i] = acc[i] / l;
    }
}


void attention_forward_v2(float* d_out, const float* d_q, const float* d_k, const float* d_v,
                          const int B, const int T, const int NH, const int HS, const int ld,
                          cudaStream_t stream) {
    if (HS % 32 != 0 || HS > V2_MAX_HS) {
        std::cerr << "attention_forward v2: HS must be a multiple of 32 and <= " << V2_MAX_HS << std::endl;
        std::exit(1);
    }
    const dim3 grid((T + V2_TQ - 1) / V2_TQ, NH, B);
    const int block = V2_TQ * 32;
    const size_t smem = (2 * V2_TK * (HS + 1) + V2_TQ * HS) * sizeof(float);
    attention_forward_kernel_v2<<<grid, block, smem, stream>>>(d_out, d_q, d_k, d_v, B, T, NH, HS, ld);
    CUDA_CHECK(cudaGetLastError());
}


void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    switch (version) {
        case 1: {
            // Block size chosen once by the occupancy API (see launch_config.h).
            // Note: on the RTX 3060 it picks 768 threads, so the 4,096 queries of the
            // reference shape become only 6 blocks for 28 SMs (measured 3.0 ms with a
            // fixed block of 128 vs. 7.0 ms with 768).
            static const int block = occupancy_block_size(attention_forward_kernel);
            const int total = B * NH * T;
            const int grid = (total + block - 1) / block;
            attention_forward_kernel<<<grid, block>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        }

        case 2:
            attention_forward_v2(d_out, d_q, d_k, d_v, B, T, NH, HS, NH * HS, 0);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

