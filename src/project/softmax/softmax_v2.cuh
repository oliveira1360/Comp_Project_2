#ifndef COMPAR2627_SOFTMAX_V2_CUH
#define COMPAR2627_SOFTMAX_V2_CUH

// Softmax V2: optimized implementation (TODO).
//
// Expected launcher signature to wire into `case 2:` of softmax_forward.cu:
//
// static inline void softmax_forward_v2(float* d_out, const float* d_inp,
//                                       const int rows, const int C);

#include <cmath>
#include <cuda_runtime.h>

#endif // COMPAR2627_SOFTMAX_V2_CUH
