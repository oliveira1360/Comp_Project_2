#include <cmath>
#include <cstdio>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

static void softmax_forward_test(const int version) {
    constexpr int B = 8, T = 128, NH = 4; // matches the assignment's reference model (Section 4)
    constexpr int rows = B * NH * T;
    constexpr int C = T;
    constexpr int N = rows * C;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_inp = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_out = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_inp, N, -3.0f, 3.0f);
    softmax_forward_cpu(h_ref, h_inp, rows, C);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp, N * sizeof(float), cudaMemcpyHostToDevice));

    softmax_forward(version, d_out, d_inp, rows, C);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(check_tensor(h_out, h_ref, N, 1e-3f, "softmax_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 50;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        softmax_forward(version, d_out, d_inp, rows, C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_inp); std::free(h_out); std::free(h_ref);
    cudaFree(d_inp); cudaFree(d_out);
}


TEST(SoftmaxForward, V1) {
    constexpr auto version = 1;
    softmax_forward_test(version);
}

TEST(SoftmaxForward, V2) {
    constexpr auto version = 2;
    softmax_forward_test(version);
}

TEST(SoftmaxForward, V3) {
    constexpr auto version = 3;
    softmax_forward_test(version);
}

TEST(SoftmaxForward, V4) {
    constexpr auto version = 4;
    softmax_forward_test(version);
}

struct SoftmaxShape {
    int rows;
    int C;
};

static void check_softmax_shape(const int version, const int rows, const int C) {
    const int N = rows * C;
    std::srand(77); // NOLINT(cert-msc51-cpp)

    std::vector<float> h_inp(N), h_out(N), h_ref(N);
    fill_random(h_inp.data(), N, -3.0f, 3.0f);
    softmax_forward_cpu(h_ref.data(), h_inp.data(), rows, C);

    float *d_inp, *d_out;
    CUDA_CHECK(cudaMalloc(&d_inp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_inp, h_inp.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0xFF, N * sizeof(float))); // NaN sentinel

    softmax_forward(version, d_out, d_inp, rows, C);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
    for (float v : h_out) ASSERT_TRUE(std::isfinite(v)) << "version=" << version;
    EXPECT_TRUE(check_tensor(h_out.data(), h_ref.data(), N, 1e-3f, "softmax_forward edge"))
        << "version=" << version << " rows=" << rows << " C=" << C;

    cudaFree(d_inp); cudaFree(d_out);
}

class SoftmaxEdgeShapes : public ::testing::TestWithParam<SoftmaxShape> {};

TEST_P(SoftmaxEdgeShapes, V2ThroughV4MatchCpuReference) {
    const SoftmaxShape s = GetParam();
    for (int version : {2, 3, 4}) {
        check_softmax_shape(version, s.rows, s.C);
    }
}

INSTANTIATE_TEST_SUITE_P(
    EdgeShapes,
    SoftmaxEdgeShapes,
    ::testing::Values(
        SoftmaxShape{4, 6},     // C < 32, C % 4 != 0 (V3 fallback to V2)
        SoftmaxShape{1, 16},    // single row, C < 128, C % 4 == 0 (V3 fast path with inactive lanes)
        SoftmaxShape{5, 33},    // non-multiple rows and channels
        SoftmaxShape{17, 128},  // exact 1 float4/lane
        SoftmaxShape{7, 256}    // C > 128 (V3 fallback to V2)
    ));

