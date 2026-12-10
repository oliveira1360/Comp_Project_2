/**
 * Tests for the causal multi-head attention kernels (attention_forward.cu).
 *
 * Every test compares the GPU output with attention_forward_cpu(), the CPU
 * reference oracle, using the tolerance of the assignment (1e-3).
 *
 *  - AttentionForward.V1 / V2: reference model shape (B=8, T=128, NH=4, HS=64);
 *    also prints the average time per launch used in the report.
 *  - AttentionForwardV2Shapes: V2 on shapes that do not match its tile sizes
 *    (T not a multiple of 8 or 32, a single token, other head sizes), which
 *    exercise the partial query group, the partial K/V tile and the causal mask.
 *  - AttentionForwardV2.InterleavedQkvLayout: V2 reading Q/K/V from one
 *    interleaved [B, T, 3C] buffer (row stride 3C), as pipelines V5-V7 do.
 *  - AttentionForwardV2.RejectsUnsupportedHeadSize: invalid HS is refused.
 */

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"

namespace {

/** Problem size of one attention call. */
struct AttentionShape {
    int batch;
    int seq_len;
    int num_heads;
    int head_size;

    int channels() const { return num_heads * head_size; }
    int elements() const { return batch * seq_len * channels(); }
};

/** Random host Q, K, V tensors plus the CPU reference output for them. */
struct HostCase {
    std::vector<float> q, k, v, expected;

    explicit HostCase(const AttentionShape &s)
        : q(s.elements()), k(s.elements()), v(s.elements()), expected(s.elements()) {
        fill_random(q.data(), s.elements(), -1.0f, 1.0f);
        fill_random(k.data(), s.elements(), -1.0f, 1.0f);
        fill_random(v.data(), s.elements(), -1.0f, 1.0f);
        attention_forward_cpu(expected.data(), q.data(), k.data(), v.data(),
                              s.batch, s.seq_len, s.num_heads, s.head_size);
    }
};

/** Owns one device buffer of `count` floats. */
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(float)));
    }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    float *get() const { return ptr_; }

    void upload(const std::vector<float> &host) const {
        CUDA_CHECK(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    std::vector<float> download() const {
        std::vector<float> host(count_);
        CUDA_CHECK(cudaMemcpy(host.data(), ptr_, count_ * sizeof(float), cudaMemcpyDeviceToHost));
        return host;
    }

private:
    float *ptr_ = nullptr;
    std::size_t count_;
};

constexpr float kTolerance = 1e-3f;

/**
 * Runs attention `version` on the reference model shape, checks it against
 * the CPU oracle and prints the average time of `reps` launches.
 */
void attention_forward_test(const int version) {
    const AttentionShape shape{8, 128, 4, 64};  // C = 256, the assignment's reference model
    const int n = shape.elements();
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    const HostCase host(shape);

    DeviceBuffer d_q(n), d_k(n), d_v(n), d_out(n);
    d_q.upload(host.q);
    d_k.upload(host.k);
    d_v.upload(host.v);

    attention_forward(version, d_out.get(), d_q.get(), d_k.get(), d_v.get(),
                      shape.batch, shape.seq_len, shape.num_heads, shape.head_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> out = d_out.download();
    EXPECT_TRUE(check_tensor(out.data(), host.expected.data(), n, kTolerance, "attention_forward"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 20;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        attention_forward(version, d_out.get(), d_q.get(), d_k.get(), d_v.get(),
                          shape.batch, shape.seq_len, shape.num_heads, shape.head_size);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

} // namespace

/** Naive kernel (one thread per query) on the reference shape. */
TEST(AttentionForward, V1) {
    attention_forward_test(1);
}

/** Shared-memory tiled kernel (one warp per query) on the reference shape. */
TEST(AttentionForward, V2) {
    attention_forward_test(2);
}

// ---------------------------------------------------------------------------
// V2 on shapes that do not line up with its tiles (8 queries per block,
// 32 keys per tile). Output buffers are filled with NaN first, so a position
// the kernel forgets to write makes the comparison fail.
// ---------------------------------------------------------------------------

class AttentionForwardV2Shapes : public ::testing::TestWithParam<AttentionShape> {};

TEST_P(AttentionForwardV2Shapes, MatchesCpuReference) {
    const AttentionShape shape = GetParam();
    const int n = shape.elements();
    std::srand(4321); // NOLINT(cert-msc51-cpp)
    const HostCase host(shape);

    DeviceBuffer d_q(n), d_k(n), d_v(n), d_out(n);
    d_q.upload(host.q);
    d_k.upload(host.k);
    d_v.upload(host.v);
    CUDA_CHECK(cudaMemset(d_out.get(), 0xFF, n * sizeof(float)));  // all-ones bit pattern = NaN

    attention_forward(2, d_out.get(), d_q.get(), d_k.get(), d_v.get(),
                      shape.batch, shape.seq_len, shape.num_heads, shape.head_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> out = d_out.download();
    EXPECT_TRUE(check_tensor(out.data(), host.expected.data(), n, kTolerance, "attention_forward v2"));
}

INSTANTIATE_TEST_SUITE_P(
    EdgeShapes, AttentionForwardV2Shapes,
    ::testing::Values(
        AttentionShape{1, 1, 1, 64},     // single token: softmax over one key
        AttentionShape{2, 37, 4, 64},    // T not a multiple of 8 (last query group partial)
        AttentionShape{3, 100, 2, 64},   // T not a multiple of 32 (last K/V tile partial)
        AttentionShape{1, 256, 4, 64},   // T = MAX_T: eight full K/V tiles
        AttentionShape{2, 77, 3, 32},    // HS = 32: one output dimension per lane
        AttentionShape{2, 65, 2, 128},   // HS = 128: largest supported head size
        AttentionShape{1, 8, 1, 96}),    // HS = 96: three dimensions per lane
    [](const ::testing::TestParamInfo<AttentionShape> &info) {
        const AttentionShape &s = info.param;
        return "B" + std::to_string(s.batch) + "_T" + std::to_string(s.seq_len) +
               "_NH" + std::to_string(s.num_heads) + "_HS" + std::to_string(s.head_size);
    });

/**
 * V2 with Q, K and V taken from one interleaved [B, T, 3C] buffer, the layout
 * produced by the single QKV GEMM of pipelines V5-V7. The row stride is 3C;
 * the output must still be a contiguous [B, T, C] tensor equal to the CPU
 * reference computed on separate Q/K/V tensors.
 */
TEST(AttentionForwardV2, InterleavedQkvLayout) {
    const AttentionShape shape{2, 50, 4, 64};
    const int c = shape.channels();
    const int rows = shape.batch * shape.seq_len;
    std::srand(99); // NOLINT(cert-msc51-cpp)
    const HostCase host(shape);

    std::vector<float> qkv(static_cast<std::size_t>(rows) * 3 * c);
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < c; i++) {
            qkv[static_cast<std::size_t>(r) * 3 * c + 0 * c + i] = host.q[static_cast<std::size_t>(r) * c + i];
            qkv[static_cast<std::size_t>(r) * 3 * c + 1 * c + i] = host.k[static_cast<std::size_t>(r) * c + i];
            qkv[static_cast<std::size_t>(r) * 3 * c + 2 * c + i] = host.v[static_cast<std::size_t>(r) * c + i];
        }
    }

    DeviceBuffer d_qkv(qkv.size()), d_out(shape.elements());
    d_qkv.upload(qkv);
    attention_forward_v2(d_out.get(), d_qkv.get(), d_qkv.get() + c, d_qkv.get() + 2 * c,
                         shape.batch, shape.seq_len, shape.num_heads, shape.head_size, 3 * c, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> out = d_out.download();
    EXPECT_TRUE(check_tensor(out.data(), host.expected.data(), shape.elements(), kTolerance,
                             "attention_forward v2 (interleaved qkv)"));
}

/**
 * V2 maps HS / 32 output dimensions to each lane, so HS must be a multiple of
 * 32 and at most 128. Other head sizes must stop the program with an error
 * instead of producing a wrong result.
 */
TEST(AttentionForwardV2, RejectsUnsupportedHeadSize) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(attention_forward_v2(nullptr, nullptr, nullptr, nullptr, 1, 4, 1, 48, 48, nullptr),
                ::testing::ExitedWithCode(1), "HS must be a multiple of 32");
    EXPECT_EXIT(attention_forward_v2(nullptr, nullptr, nullptr, nullptr, 1, 4, 1, 160, 160, nullptr),
                ::testing::ExitedWithCode(1), "HS must be a multiple of 32");
}
