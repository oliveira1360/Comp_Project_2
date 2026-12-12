/**
 * Benchmark: attention time as a function of the sequence length T.
 *
 * For each T it checks the kernel against the CPU reference and prints the
 * median time of one launch, as CSV (version, T, microseconds). Batch, heads and
 * head size stay at the reference values (B = 8, NH = 4, HS = 64). V1 is limited to
 * T <= 256 (MAX_T in attention_forward.cu), V2 has no limit.
 *
 * Usage: attention_scaling
 * The exit code is 1 if any output differs from the CPU reference.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#include "project.h"
#include "reference.h"
#include "rng.h"

namespace {

constexpr int kBatch = 8;
constexpr int kHeads = 4;
constexpr int kHeadSize = 64;
constexpr int kMaxSeqLenV1 = 256;
constexpr float kTolerance = 1e-3f;

float *copy_to_device(const std::vector<float> &host) {
    float *device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    return device;
}

/** Median over several samples of the average launch time, in microseconds. */
template <class Launch>
float median_launch_us(Launch launch) {
    constexpr int kSamples = 21;
    constexpr int kLaunchesPerSample = 20;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> samples(kSamples);
    for (float &sample : samples) {
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < kLaunchesPerSample; i++) launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        sample = ms * 1000.0f / kLaunchesPerSample;
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::nth_element(samples.begin(), samples.begin() + kSamples / 2, samples.end());
    return samples[kSamples / 2];
}

/** Checks and times every version that supports `seq_len`; returns false on a wrong result. */
bool measure_seq_len(const int seq_len) {
    const int elements = kBatch * seq_len * kHeads * kHeadSize;
    std::vector<float> q(elements), k(elements), v(elements), expected(elements), actual(elements);
    fill_random(q.data(), elements, -1.0f, 1.0f);
    fill_random(k.data(), elements, -1.0f, 1.0f);
    fill_random(v.data(), elements, -1.0f, 1.0f);
    attention_forward_cpu(expected.data(), q.data(), k.data(), v.data(), kBatch, seq_len, kHeads, kHeadSize);

    float *d_q = copy_to_device(q), *d_k = copy_to_device(k), *d_v = copy_to_device(v);
    float *d_out = copy_to_device(actual);
    bool all_correct = true;
    for (const int version : {1, 2}) {
        if (version == 1 && seq_len > kMaxSeqLenV1) continue;
        const auto launch = [&] {
            attention_forward(version, d_out, d_q, d_k, d_v, kBatch, seq_len, kHeads, kHeadSize);
        };
        launch();
        CUDA_CHECK(cudaMemcpy(actual.data(), d_out, elements * sizeof(float), cudaMemcpyDeviceToHost));
        all_correct &= check_tensor(actual.data(), expected.data(), elements, kTolerance, "attention_scaling") == 1;
        printf("V%d,%d,%.1f\n", version, seq_len, median_launch_us(launch));
    }
    for (float *buffer : {d_q, d_k, d_v, d_out}) CUDA_CHECK(cudaFree(buffer));
    return all_correct;
}

} // namespace

int main() {
    std::srand(1234); // NOLINT(cert-msc51-cpp) fixed seed: reproducible inputs
    printf("version,T,us\n");
    bool all_correct = true;
    for (const int seq_len : {32, 64, 128, 256, 512, 1024}) all_correct &= measure_seq_len(seq_len);
    return all_correct ? 0 : 1;
}
