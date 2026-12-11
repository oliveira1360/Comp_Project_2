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
//
// The head size is a template parameter: with HS known at compile time the
// index math (i / HS, i % HS) becomes shifts, the loops are fully unrolled and
// the shared-memory reads of the query are vectorized. On the reference shape
// this cut the executed instructions by ~36% and the time by ~1/3 compared
// with a runtime HS. attention_forward_v2() picks the instance (32, 64, 96, 128).
//
// Q, K and V are read from global memory as float4 (16 bytes per load), which
// needs `ld` and the base pointers to be multiples of 4 floats.
// ---------------------------------------------------------------------------
constexpr int V2_TQ = 8;      // queries (= warps) per block
constexpr int V2_TK = 32;     // keys per shared-memory tile (one per lane)
constexpr int V2_MAX_HS = 128;

/** Dynamic shared memory of one V2 block: K and V tiles (padded rows) plus the block's queries. */
constexpr size_t attention_v2_smem_bytes(int HS) {
    return (2 * V2_TK * (HS + 1) + V2_TQ * HS) * sizeof(float);
}

template <int HS>
__global__ static void attention_forward_kernel_v2(float* __restrict__ out, const float* __restrict__ q,
                                                   const float* __restrict__ k, const float* __restrict__ v,
                                                   int B, int T, int NH, int ld) {
    static_assert(HS % 32 == 0 && HS <= V2_MAX_HS, "HS must be a multiple of 32 and <= V2_MAX_HS");
    constexpr int ks = HS + 1;             // +1 padding: lanes read different K rows -> no bank conflicts
    constexpr int nd = HS / 32;            // output dims per lane
    constexpr int hs4 = HS / 4;            // float4 per row
    extern __shared__ float smem[];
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
    const float scale = rsqrtf(static_cast<float>(HS));

    const size_t head_off = static_cast<size_t>(h) * HS;

    // Load the block's queries into shared memory (coalesced float4 loads; sQ rows are not padded).
    for (int i = threadIdx.x; i < V2_TQ * hs4; i += blockDim.x) {
        const int row = i / hs4, col = (i % hs4) * 4;
        const int tq = q0 + row;
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tq < T) val = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(b) * T + tq) * ld + head_off + col);
        *reinterpret_cast<float4*>(sQ + row * HS + col) = val;
    }

    float m = -INFINITY;                   // running max of the scores
    float l = 0.0f;                        // running sum of exp(score - m)
    float acc[nd] = {};                    // running weighted sum of V (this lane's dims)

    // Causal: the last query of the block only needs keys 0 .. last_key.
    const int last_key = min(q0 + V2_TQ - 1, T - 1);

    for (int k0 = 0; k0 <= last_key; k0 += V2_TK) {
        __syncthreads();                   // previous tile no longer in use
        // float4 global loads; the padded shared rows (HS + 1) are written one float at a time.
        for (int i = threadIdx.x; i < V2_TK * hs4; i += blockDim.x) {
            const int row = i / hs4, col = (i % hs4) * 4;
            const int key = k0 + row;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = kv;
            if (key < T) {
                const size_t g = (static_cast<size_t>(b) * T + key) * ld + head_off + col;
                kv = *reinterpret_cast<const float4*>(k + g);
                vv = *reinterpret_cast<const float4*>(v + g);
            }
            float* dk = sK + row * ks + col;
            float* dv = sV + row * ks + col;
            dk[0] = kv.x; dk[1] = kv.y; dk[2] = kv.z; dk[3] = kv.w;
            dv[0] = vv.x; dv[1] = vv.y; dv[2] = vv.z; dv[3] = vv.w;
        }
        __syncthreads();

        if (t >= T || k0 > t) continue;    // warp-uniform: nothing to do for this query in this tile

        // 1. Score of key (k0 + lane).
        const int key = k0 + lane;
        float score = -INFINITY;
        if (key <= t) {
            float dot = 0.0f;
#pragma unroll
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
#pragma unroll
        for (int i = 0; i < nd; i++) acc[i] *= corr;

        // 3. acc += p_j * V[j] for every valid key j of the tile.
        const int n_valid = min(V2_TK, t - k0 + 1);
        for (int j = 0; j < n_valid; j++) {
            const float pj = __shfl_sync(0xffffffff, p, j);
#pragma unroll
            for (int i = 0; i < nd; i++) acc[i] += pj * sV[j * ks + lane + 32 * i];
        }
        m = m_new;
    }

    if (t < T) {
        float* ot = out + (static_cast<size_t>(b) * T + t) * C + head_off;
#pragma unroll
        for (int i = 0; i < nd; i++) ot[lane + 32 * i] = acc[i] / l;
    }
}

/** Launches the V2 instance compiled for head size HS. */
template <int HS>
static void launch_attention_v2(float* d_out, const float* d_q, const float* d_k, const float* d_v,
                                int B, int T, int NH, int ld, cudaStream_t stream) {
    const dim3 grid((T + V2_TQ - 1) / V2_TQ, NH, B);
    attention_forward_kernel_v2<HS><<<grid, V2_TQ * 32, attention_v2_smem_bytes(HS), stream>>>(
        d_out, d_q, d_k, d_v, B, T, NH, ld);
}

/**
 * Validates the attention dimensions shared by V1 and V2. Negative values stop the
 * program with an error; returns false when one of them is 0, because then there is
 * nothing to compute (and a grid with 0 blocks would be an invalid launch).
 */
static bool attention_has_work(const char* caller, const int B, const int T, const int NH, const int HS) {
    if (B < 0 || T < 0 || NH < 0 || HS < 0) {
        std::cerr << caller << ": B, T, NH and HS must not be negative (got B=" << B << ", T=" << T
                  << ", NH=" << NH << ", HS=" << HS << ")" << std::endl;
        std::exit(1);
    }
    return B > 0 && T > 0 && NH > 0 && HS > 0;
}

void attention_forward_v2(float* d_out, const float* d_q, const float* d_k, const float* d_v,
                          const int B, const int T, const int NH, const int HS, const int ld,
                          cudaStream_t stream) {
    if (!attention_has_work("attention_forward v2", B, T, NH, HS)) return;
    if (ld % 4 != 0 || !is_float4_aligned(d_q) || !is_float4_aligned(d_k) || !is_float4_aligned(d_v)) {
        std::cerr << "attention_forward v2: q, k, v and ld must be multiples of 4 floats (float4 loads)" << std::endl;
        std::exit(1);
    }
    switch (HS) {
        case 32:  launch_attention_v2<32>(d_out, d_q, d_k, d_v, B, T, NH, ld, stream); break;
        case 64:  launch_attention_v2<64>(d_out, d_q, d_k, d_v, B, T, NH, ld, stream); break;
        case 96:  launch_attention_v2<96>(d_out, d_q, d_k, d_v, B, T, NH, ld, stream); break;
        case 128: launch_attention_v2<128>(d_out, d_q, d_k, d_v, B, T, NH, ld, stream); break;
        default:
            std::cerr << "attention_forward v2: HS must be a multiple of 32 and <= " << V2_MAX_HS << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}


void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    if (!attention_has_work("attention_forward", B, T, NH, HS)) return;
    switch (version) {
        case 1: {
            // V1 keeps the scores of one query in a local array of MAX_T floats; V2 has no such limit.
            if (T > MAX_T) {
                std::cerr << "attention_forward v1: T=" << T << " exceeds MAX_T=" << MAX_T
                          << ", bump MAX_T in attention_forward.cu or use version 2" << std::endl;
                std::exit(1);
            }
            // One thread per query, so the grid is small (4,096 threads on the reference
            // shape). The occupancy API alone picks 768 threads -> 6 blocks for 28 SMs
            // (7.0 ms); block_size_for_grid shrinks the block until every SM gets about
            // two blocks, which gives 64 threads -> 64 blocks (2.8 ms, vs 3.0 ms with 128).
            static const int max_block = occupancy_block_size(attention_forward_kernel);
            static const int sm_count = device_sm_count();
            const int total = B * NH * T;
            const int block = block_size_for_grid(max_block, total, sm_count);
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

