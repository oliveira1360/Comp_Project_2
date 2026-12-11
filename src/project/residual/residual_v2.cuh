#ifndef COMPAR2627_RESIDUAL_V2_CUH
#define COMPAR2627_RESIDUAL_V2_CUH

// Residual V2: optimized implementation (TODO).
//
// Expected launcher signature to wire into `case 2:` of residual_forward.cu:
//
// static inline void residual_forward_v2(float* d_out, const float* d_a,
//                                        const float* d_b, const int N,
//                                        cudaStream_t stream);

#include <cuda_runtime.h>

#endif // COMPAR2627_RESIDUAL_V2_CUH
