#ifndef COMPAR2627_LAUNCH_CONFIG_H
#define COMPAR2627_LAUNCH_CONFIG_H

// Launch-configuration helpers shared by the kernel launchers.
// Include only from .cu files (needs the CUDA runtime).

#include <cstdint>
#include <cuda_runtime.h>
#include "project.h"

/**
 * Block size that maximizes the theoretical occupancy of `kernel` on the
 * current device, as computed by cudaOccupancyMaxPotentialBlockSize from the
 * kernel's register and shared-memory usage.
 *
 * Maximum occupancy is not always minimum time, so callers should measure the
 * result. Call it once per kernel and cache the value (for example in a
 * function-local static): the query has a cost and the answer does not change
 * while the program runs.
 *
 * @param kernel        the __global__ function that will be launched
 * @param dynamic_smem  dynamic shared memory per block, in bytes
 * @return a block size in threads, a multiple of the warp size (32)
 */
template <class Kernel>
int occupancy_block_size(Kernel kernel, size_t dynamic_smem = 0) {
    int min_grid_size = 0;  // smallest grid that fills the device; not needed by the callers
    int block_size = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, kernel, dynamic_smem));
    return block_size;
}

/** Threads per warp on every NVIDIA GPU so far; block sizes are multiples of it. */
constexpr int kWarpSize = 32;

/** Number of streaming multiprocessors (SMs) of the current device. */
inline int device_sm_count() {
    int device = 0;
    int sm_count = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    return sm_count;
}

/**
 * Block size for a 1D launch of `total_threads` threads that keeps every SM busy.
 *
 * The occupancy API (occupancy_block_size) only looks at one SM: for a small
 * grid its large blocks leave most SMs idle (attention V1 with 4,096 threads and
 * 768-thread blocks gets 6 blocks for 28 SMs). This returns `max_block` when the
 * grid already has at least `min_blocks_per_sm` blocks per SM, and otherwise the
 * largest multiple of the warp size that reaches that many blocks, never below
 * one warp.
 *
 * @param max_block          upper bound, normally occupancy_block_size(kernel); a positive multiple of 32
 * @param total_threads      threads the launch needs (one per work item); values <= 0 give one warp
 * @param sm_count           SMs of the device (device_sm_count())
 * @param min_blocks_per_sm  blocks wanted per SM so that no SM is left without work
 * @return a block size in [32, max_block], multiple of 32
 */
constexpr int block_size_for_grid(int max_block, int total_threads, int sm_count, int min_blocks_per_sm = 2) {
    const int target_blocks = sm_count * min_blocks_per_sm;
    if (total_threads <= 0 || target_blocks <= 0) return kWarpSize;
    if ((total_threads + max_block - 1) / max_block >= target_blocks) return max_block;
    const int block = (total_threads / target_blocks) / kWarpSize * kWarpSize;
    return block < kWarpSize ? kWarpSize : block;
}

/**
 * True when `ptr` can be read or written as float4, i.e. it is 16-byte aligned.
 * Kernels that use float4 accesses (GELU V2, attention V2) check their pointers
 * with this before the launch, because a misaligned float4 access faults on the GPU.
 */
inline bool is_float4_aligned(const void* ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % sizeof(float4) == 0;
}

#endif // COMPAR2627_LAUNCH_CONFIG_H
