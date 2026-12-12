// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "launch_config.h"

// V1 keeps the scores of one query in a per-thread array of this many floats.
#define MAX_T 256

// ---------------------------------------------------------------------------
// V1: one thread per query.
//
// Each thread owns one (batch, head, query position) and does the whole
// computation alone: the causal scores against every earlier key, the softmax
// over them and the weighted sum of the values. Q, K and V are read straight
// from global memory, so every query re-reads all the keys and values before it.
// ---------------------------------------------------------------------------
__global__ static void attention_forward_kernel(float* out, const float* q, const float* k, const float* v, int B, int T, int NH, int HS) {
    const int query_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (query_index >= B * NH * T) return;

    const int query_pos = query_index % T;
    const int head = (query_index / T) % NH;
    const int batch = query_index / (T * NH);

    const int C = NH * HS;
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));
    const size_t head_offset = static_cast<size_t>(head) * HS;

    const float* query_row = q + (static_cast<size_t>(batch) * T + query_pos) * C + head_offset;

    // 1. Scaled dot product with every key at or before this query (causal mask).
    float scores[MAX_T];
    float max_score = -1e30f;
    for (int key_pos = 0; key_pos <= query_pos; key_pos++) {
        const float* key_row = k + (static_cast<size_t>(batch) * T + key_pos) * C + head_offset;
        float dot = 0.0f;
        for (int dim = 0; dim < HS; dim++) dot += query_row[dim] * key_row[dim];
        dot *= scale;
        scores[key_pos] = dot;
        if (dot > max_score) max_score = dot;
    }

    // 2. Softmax: subtract the maximum before exp so it cannot overflow.
    float sum = 0.0f;
    for (int key_pos = 0; key_pos <= query_pos; key_pos++) {
        const float exp_score = expf(scores[key_pos] - max_score);
        scores[key_pos] = exp_score;
        sum += exp_score;
    }
    for (int key_pos = 0; key_pos <= query_pos; key_pos++) scores[key_pos] /= sum;

    // 3. Output = sum of the value rows weighted by the softmax probabilities.
    float* out_row = out + (static_cast<size_t>(batch) * T + query_pos) * C + head_offset;
    for (int dim = 0; dim < HS; dim++) out_row[dim] = 0.0f;
    for (int key_pos = 0; key_pos <= query_pos; key_pos++) {
        const float* value_row = v + (static_cast<size_t>(batch) * T + key_pos) * C + head_offset;
        const float weight = scores[key_pos];
        for (int dim = 0; dim < HS; dim++) out_row[dim] += weight * value_row[dim];
    }
}


// ---------------------------------------------------------------------------
// V2: shared-memory tiling + one warp per query + online softmax.
//
// Grid:  (ceil(T / V2_QUERIES_PER_BLOCK), NH, B) -> one block per group of
//        consecutive queries of one (batch, head).
// Block: V2_QUERIES_PER_BLOCK warps -> warp w handles the block's w-th query.
//
// The block walks over the keys in tiles of V2_KEYS_PER_TILE (one key per
// lane). Each K/V tile is loaded once from global memory into shared memory
// and then reused by every query of the block, instead of being re-read from
// global memory by each query as in V1.
//
// Inside a tile, lane j computes the score of the tile's j-th key; the warp
// then updates a running maximum and a running sum ("online softmax"), so the
// scores never need to be stored and K/V are read only once per tile. Each
// lane owns HS / 32 output dimensions (lane, lane + 32, ...).
//
// `ld` is the row stride (in floats) of q, k and v: C for separate [B, T, C]
// buffers, 3 * C when they are slices of one interleaved [B, T, 3C] QKV buffer
// (pipelines V5-V7). `out` is always a contiguous [B, T, C] tensor.
//
// The head size is a template parameter: with HS known at compile time the
// compiler fully unrolls the loops over the head dimension and turns the index
// arithmetic (i / HS, i % HS) into shifts. attention_forward_v2() picks the
// instance for HS = 32, 64, 96 or 128.
//
// Q, K and V are read from global memory as float4 (16 bytes per load), which
// needs `ld` and the base pointers to be multiples of 4 floats.
// ---------------------------------------------------------------------------
constexpr int V2_QUERIES_PER_BLOCK = 8;   // one warp per query
constexpr int V2_KEYS_PER_TILE = 32;      // one key per lane
constexpr int V2_MAX_HS = 128;

/** Dynamic shared memory of one V2 block: K and V tiles (padded rows) plus the block's queries. */
constexpr size_t attention_v2_smem_bytes(int HS) {
    return (2 * V2_KEYS_PER_TILE * (HS + 1) + V2_QUERIES_PER_BLOCK * HS) * sizeof(float);
}

template <int HS>
__global__ static void attention_forward_kernel_v2(float* __restrict__ out, const float* __restrict__ q,
                                                   const float* __restrict__ k, const float* __restrict__ v,
                                                   int B, int T, int NH, int ld) {
    static_assert(HS % 32 == 0 && HS <= V2_MAX_HS, "HS must be a multiple of 32 and <= V2_MAX_HS");
    // Rows of the K/V tiles get one padding float, so the lanes of a warp, which
    // read different rows at the same column, hit different shared-memory banks.
    constexpr int padded_row = HS + 1;
    constexpr int dims_per_lane = HS / 32;
    constexpr int float4_per_row = HS / 4;
    extern __shared__ float shared[];
    float* key_tile = shared;                                          // [V2_KEYS_PER_TILE][padded_row]
    float* value_tile = key_tile + V2_KEYS_PER_TILE * padded_row;      // [V2_KEYS_PER_TILE][padded_row]
    float* block_queries = value_tile + V2_KEYS_PER_TILE * padded_row; // [V2_QUERIES_PER_BLOCK][HS]

    const int batch = blockIdx.z;
    const int head = blockIdx.y;
    const int first_query = blockIdx.x * V2_QUERIES_PER_BLOCK;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int query_pos = first_query + warp;
    const int C = NH * HS;                 // row stride of `out`
    const float scale = rsqrtf(static_cast<float>(HS));
    const size_t head_offset = static_cast<size_t>(head) * HS;

    // Load the block's queries into shared memory (coalesced float4 loads; these rows are not padded).
    for (int chunk = threadIdx.x; chunk < V2_QUERIES_PER_BLOCK * float4_per_row; chunk += blockDim.x) {
        const int row = chunk / float4_per_row, col = (chunk % float4_per_row) * 4;
        const int row_query_pos = first_query + row;
        float4 values = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row_query_pos < T)
            values = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(batch) * T + row_query_pos) * ld + head_offset + col);
        *reinterpret_cast<float4*>(block_queries + row * HS + col) = values;
    }

    float running_max = -INFINITY;         // largest score seen so far
    float running_sum = 0.0f;              // sum of exp(score - running_max)
    float weighted_values[dims_per_lane] = {};  // sum of exp(score - running_max) * V, this lane's dims

    // Causal mask at block level: the block's last query only needs keys up to its own position.
    const int last_key = min(first_query + V2_QUERIES_PER_BLOCK - 1, T - 1);

    for (int tile_start = 0; tile_start <= last_key; tile_start += V2_KEYS_PER_TILE) {
        __syncthreads();                   // every warp is done with the previous tile
        // float4 global loads; the padded shared rows are written one float at a time.
        for (int chunk = threadIdx.x; chunk < V2_KEYS_PER_TILE * float4_per_row; chunk += blockDim.x) {
            const int row = chunk / float4_per_row, col = (chunk % float4_per_row) * 4;
            const int key_pos = tile_start + row;
            float4 key_chunk = make_float4(0.0f, 0.0f, 0.0f, 0.0f), value_chunk = key_chunk;
            if (key_pos < T) {
                const size_t global_offset = (static_cast<size_t>(batch) * T + key_pos) * ld + head_offset + col;
                key_chunk = *reinterpret_cast<const float4*>(k + global_offset);
                value_chunk = *reinterpret_cast<const float4*>(v + global_offset);
            }
            float* key_dst = key_tile + row * padded_row + col;
            float* value_dst = value_tile + row * padded_row + col;
            key_dst[0] = key_chunk.x; key_dst[1] = key_chunk.y; key_dst[2] = key_chunk.z; key_dst[3] = key_chunk.w;
            value_dst[0] = value_chunk.x; value_dst[1] = value_chunk.y; value_dst[2] = value_chunk.z; value_dst[3] = value_chunk.w;
        }
        __syncthreads();                   // the tile is complete

        // Warp-uniform: this query has no key in this tile (or the warp has no query).
        if (query_pos >= T || tile_start > query_pos) continue;

        // 1. Score of the tile's key number `lane`.
        const int key_pos = tile_start + lane;
        float score = -INFINITY;
        if (key_pos <= query_pos) {
            float dot = 0.0f;
#pragma unroll
            for (int dim = 0; dim < HS; dim++) dot += block_queries[warp * HS + dim] * key_tile[lane * padded_row + dim];
            score = dot * scale;
        }

        // 2. Online softmax: fold this tile into the running maximum and sum.
        float tile_max = score;
        for (int offset = 16; offset > 0; offset >>= 1)
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, offset));
        const float new_max = fmaxf(running_max, tile_max);
        const float rescale = expf(running_max - new_max);   // re-bases what was accumulated on the new maximum
        const float weight = (key_pos <= query_pos) ? expf(score - new_max) : 0.0f;
        float tile_weight_sum = weight;
        for (int offset = 16; offset > 0; offset >>= 1)
            tile_weight_sum += __shfl_xor_sync(0xffffffff, tile_weight_sum, offset);
        running_sum = running_sum * rescale + tile_weight_sum;
#pragma unroll
        for (int i = 0; i < dims_per_lane; i++) weighted_values[i] *= rescale;

        // 3. Add weight_j * V[j] for every key j of the tile that this query can see.
        const int visible_keys = min(V2_KEYS_PER_TILE, query_pos - tile_start + 1);
        for (int key_in_tile = 0; key_in_tile < visible_keys; key_in_tile++) {
            const float key_weight = __shfl_sync(0xffffffff, weight, key_in_tile);
#pragma unroll
            for (int i = 0; i < dims_per_lane; i++)
                weighted_values[i] += key_weight * value_tile[key_in_tile * padded_row + lane + 32 * i];
        }
        running_max = new_max;
    }

    if (query_pos < T) {
        float* out_row = out + (static_cast<size_t>(batch) * T + query_pos) * C + head_offset;
#pragma unroll
        for (int i = 0; i < dims_per_lane; i++) out_row[lane + 32 * i] = weighted_values[i] / running_sum;
    }
}

/** Launches the V2 instance compiled for head size HS. */
template <int HS>
static void launch_attention_v2(float* d_out, const float* d_q, const float* d_k, const float* d_v,
                                int B, int T, int NH, int ld, cudaStream_t stream) {
    const dim3 grid((T + V2_QUERIES_PER_BLOCK - 1) / V2_QUERIES_PER_BLOCK, NH, B);
    attention_forward_kernel_v2<HS><<<grid, V2_QUERIES_PER_BLOCK * 32, attention_v2_smem_bytes(HS), stream>>>(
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
            // One thread per query gives a small grid, so the occupancy maximum alone could
            // leave SMs without blocks; block_size_for_grid shrinks the block until every
            // SM gets at least two.
            static const int max_block = occupancy_block_size(attention_forward_kernel);
            static const int sm_count = device_sm_count();
            const int query_count = B * NH * T;
            const int block = block_size_for_grid(max_block, query_count, sm_count);
            const int grid = (query_count + block - 1) / block;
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

