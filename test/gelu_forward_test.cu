/**
 * Tests for the GELU kernels (gelu_forward.cu) against gelu_forward_cpu().
 *
 *  - Gelu.V1 / Gelu.V2: 1M elements, checked and timed (numbers used in the report).
 *  - GeluV2Sizes: V2 on sizes that are not a multiple of 4, where the last
 *    N % 4 elements are handled by the scalar tail instead of a float4.
 *  - GeluInputs: N = 0 is a no-op, negative N is refused, V2 refuses pointers
 *    that are not 16-byte aligned while V1 (scalar accesses) accepts them.
 *  - LaunchConfig: the occupancy-based block size used by the launchers.
 */

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"
#include "launch_config.h"

/** Checks GELU `version` on 1M elements and prints the average time of 100 launches. */
static void check_gelu_and_print_time(const int version) {
    constexpr int N = 1 << 20; // 1M elements; big enough that timing isn't launch-overhead-dominated
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_inp = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -3.0f, 3.0f);
    gelu_forward_cpu(h_ref, h_inp, N);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp, N * sizeof(float), cudaMemcpyHostToDevice));

    gelu_forward(version, d_out, d_inp, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "gelu_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        gelu_forward(version, d_out, d_inp, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::free(h_inp); std::free(h_out); std::free(h_ref);
    cudaFree(d_inp); cudaFree(d_out);
}


/** Scalar kernel: one element per thread. */
TEST(Gelu, V1) {
    constexpr auto version = 1;
    check_gelu_and_print_time(version);
}

/** Vectorized kernel: one float4 (4 elements) per thread. */
TEST(Gelu, V2) {
    constexpr auto version = 2;
    check_gelu_and_print_time(version);
}

/**
 * GELU V2 on sizes where N % 4 != 0 (and N < 4, where there is no complete
 * float4 at all). The output is filled with NaN first, so an element that
 * neither the float4 path nor the scalar tail writes makes the check fail.
 */
class GeluV2Sizes : public ::testing::TestWithParam<int> {};

TEST_P(GeluV2Sizes, MatchesCpuReference) {
    const int n = GetParam();
    std::srand(77); // NOLINT(cert-msc51-cpp)
    std::vector<float> h_inp(n), h_ref(n), h_out(n);
    fill_random(h_inp.data(), n, -3.0f, 3.0f);
    gelu_forward_cpu(h_ref.data(), h_inp.data(), n);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0xFF, n * sizeof(float)));  // all-ones bit pattern = NaN

    gelu_forward(2, d_out, d_inp, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out.data(), h_ref.data(), n, 1e-3f, "gelu_forward v2"));

    cudaFree(d_inp);
    cudaFree(d_out);
}

INSTANTIATE_TEST_SUITE_P(TailSizes, GeluV2Sizes, ::testing::Values(1, 3, 4, 5, 1023, 1025, (1 << 20) + 3));
// ---------------------------------------------------------------------------
// Input validation of gelu_forward().
// ---------------------------------------------------------------------------

/**
 * N = 0 means there is nothing to compute: no kernel may be launched (a grid of
 * 0 blocks is an invalid launch) and the output must stay untouched.
 */
TEST(GeluInputs, EmptyInputIsNoOp) {
    constexpr int kSentinelCount = 8;
    const std::vector<float> sentinel(kSentinelCount, 42.0f);
    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, kSentinelCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, kSentinelCount * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_out, sentinel.data(), kSentinelCount * sizeof(float), cudaMemcpyHostToDevice));

    for (const int version : {1, 2}) gelu_forward(version, d_out, d_inp, 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<float> after(kSentinelCount);
    CUDA_CHECK(cudaMemcpy(after.data(), d_out, kSentinelCount * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_EQ(after, sentinel);
    cudaFree(d_inp);
    cudaFree(d_out);
}

/** A negative element count is a caller bug and stops with an error. */
TEST(GeluInputs, RejectsNegativeSize) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    for (const int version : {1, 2})
        EXPECT_EXIT(gelu_forward(version, nullptr, nullptr, -1), ::testing::ExitedWithCode(1), "must not be negative");
}

/**
 * V2 reads and writes float4, which needs 16-byte aligned pointers. A pointer one
 * float past an aligned address (input or output) must stop with a clear error
 * before the launch instead of faulting inside the kernel.
 */
TEST(GeluInputs, V2RejectsMisalignedPointers) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    float *buffer;
    CUDA_CHECK(cudaMalloc(&buffer, 64 * sizeof(float)));   // cudaMalloc memory is 256-byte aligned
    EXPECT_EXIT(gelu_forward(2, buffer, buffer + 1, 16), ::testing::ExitedWithCode(1), "16-byte aligned");
    EXPECT_EXIT(gelu_forward(2, buffer + 1, buffer, 16), ::testing::ExitedWithCode(1), "16-byte aligned");
    cudaFree(buffer);
}

/** V1 uses scalar accesses, so the same misaligned pointers are valid and give the CPU result. */
TEST(GeluInputs, V1AcceptsMisalignedPointers) {
    constexpr int n = 1001;
    std::srand(55); // NOLINT(cert-msc51-cpp)
    std::vector<float> h_inp(n), h_ref(n), h_out(n);
    fill_random(h_inp.data(), n, -3.0f, 3.0f);
    gelu_forward_cpu(h_ref.data(), h_inp.data(), n);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, (n + 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, (n + 1) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp + 1, h_inp.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    gelu_forward(1, d_out + 1, d_inp + 1, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out + 1, n * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out.data(), h_ref.data(), n, 1e-3f, "gelu_forward v1 (misaligned)"));
    cudaFree(d_inp);
    cudaFree(d_out);
}

// ---------------------------------------------------------------------------
// occupancy_block_size() (launch_config.h), used by the GELU and attention V1
// launchers to pick their block size.
// ---------------------------------------------------------------------------

/** Minimal kernel used only to query the occupancy API. */
__global__ static void occupancy_probe_kernel(float* out) {
    out[blockIdx.x * blockDim.x + threadIdx.x] = 1.0f;
}

/** Number of resident threads per SM when `kernel` is launched with `block` threads. */
template <class Kernel>
static int resident_threads_per_sm(Kernel kernel, int block, size_t dynamic_smem = 0) {
    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, block, dynamic_smem));
    return blocks_per_sm * block;
}

/**
 * The chosen block size must be launchable (a positive multiple of the warp
 * size, at most the device limit) and no other multiple of 32 may give more
 * resident threads per SM.
 */
TEST(LaunchConfig, OccupancyBlockSizeIsValidAndMaximal) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const int block = occupancy_block_size(occupancy_probe_kernel);
    EXPECT_GT(block, 0);
    EXPECT_EQ(block % prop.warpSize, 0);
    EXPECT_LE(block, prop.maxThreadsPerBlock);

    const int best = resident_threads_per_sm(occupancy_probe_kernel, block);
    for (int candidate = prop.warpSize; candidate <= prop.maxThreadsPerBlock; candidate += prop.warpSize)
        EXPECT_LE(resident_threads_per_sm(occupancy_probe_kernel, candidate), best) << "block " << candidate;
}

/**
 * Dynamic shared memory limits how many blocks fit on an SM. With 40 KB per
 * block the helper must still return a block size that can actually run
 * (at least one resident block per SM).
 */
TEST(LaunchConfig, OccupancyBlockSizeRespectsDynamicSharedMemory) {
    constexpr size_t smem = 40 * 1024;
    const int block = occupancy_block_size(occupancy_probe_kernel, smem);
    EXPECT_GT(block, 0);
    EXPECT_GE(resident_threads_per_sm(occupancy_probe_kernel, block, smem), block);
}
