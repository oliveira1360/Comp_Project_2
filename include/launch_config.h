#ifndef COMPAR2627_LAUNCH_CONFIG_H
#define COMPAR2627_LAUNCH_CONFIG_H

// Launch-configuration helpers shared by the kernel launchers.
// Include only from .cu files (needs the CUDA runtime).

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

#endif // COMPAR2627_LAUNCH_CONFIG_H
