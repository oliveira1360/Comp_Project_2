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
 *    exercise the partial query group, the partial K/V tile and the causal mask,
 *    and on sequences longer than MAX_T (V2 has no limit on T).
 *  - AttentionForwardV2.InterleavedQkvLayout: V2 reading Q/K/V from one
 *    interleaved [B, T, 3C] buffer (row stride 3C), as pipelines V5-V7 do.
 *  - AttentionForwardV2.RejectsUnsupportedHeadSize: invalid HS is refused.
 *  - AttentionForwardV2.RejectsMisalignedQkv: strides or pointers that do not
 *    allow float4 loads are refused.
 *  - AttentionForwardV1Shapes: V1 on shapes whose grids take different
 *    branches of block_size_for_grid().
 *  - AttentionForwardV1.RejectsSequenceLongerThanMaxT: V1 refuses T > MAX_T.
 *  - AttentionForwardInputs: empty shapes are a no-op, negative ones are refused.
 *  - BlockSizeForGrid: the grid-aware block size used by the V1 launcher.
 */

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <gtest/gtest.h>

#include "project.h"
#include "rng.h"
#include "reference.h"
#include "launch_config.h"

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

    explicit HostCase(const AttentionShape &shape)
        : q(shape.elements()), k(shape.elements()), v(shape.elements()), expected(shape.elements()) {
        fill_random(q.data(), shape.elements(), -1.0f, 1.0f);
        fill_random(k.data(), shape.elements(), -1.0f, 1.0f);
        fill_random(v.data(), shape.elements(), -1.0f, 1.0f);
        attention_forward_cpu(expected.data(), q.data(), k.data(), v.data(),
                              shape.batch, shape.seq_len, shape.num_heads, shape.head_size);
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
void check_attention_and_print_time(const int version) {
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
    check_attention_and_print_time(1);
}

/** Shared-memory tiled kernel (one warp per query) on the reference shape. */
TEST(AttentionForward, V2) {
    check_attention_and_print_time(2);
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
        AttentionShape{1, 8, 1, 96},     // HS = 96: three dimensions per lane
        AttentionShape{1, 512, 2, 64},   // T = 2 * MAX_T: only V1 is limited by MAX_T
        AttentionShape{1, 1000, 1, 64}), // long T, not a multiple of 8 or 32
    [](const ::testing::TestParamInfo<AttentionShape> &info) {
        const AttentionShape &shape = info.param;
        return "B" + std::to_string(shape.batch) + "_T" + std::to_string(shape.seq_len) +
               "_NH" + std::to_string(shape.num_heads) + "_HS" + std::to_string(shape.head_size);
    });

/**
 * V2 with Q, K and V taken from one interleaved [B, T, 3C] buffer, the layout
 * produced by the single QKV GEMM of pipelines V5-V7. The row stride is 3C;
 * the output must still be a contiguous [B, T, C] tensor equal to the CPU
 * reference computed on separate Q/K/V tensors.
 */
TEST(AttentionForwardV2, InterleavedQkvLayout) {
    const AttentionShape shape{2, 50, 4, 64};
    const int channels = shape.channels();
    const int rows = shape.batch * shape.seq_len;
    std::srand(99); // NOLINT(cert-msc51-cpp)
    const HostCase host(shape);

    // Row r of the interleaved buffer is [q_r | k_r | v_r].
    std::vector<float> qkv(static_cast<std::size_t>(rows) * 3 * channels);
    for (int row = 0; row < rows; row++) {
        const std::size_t qkv_row = static_cast<std::size_t>(row) * 3 * channels;
        const std::size_t tensor_row = static_cast<std::size_t>(row) * channels;
        for (int channel = 0; channel < channels; channel++) {
            qkv[qkv_row + 0 * channels + channel] = host.q[tensor_row + channel];
            qkv[qkv_row + 1 * channels + channel] = host.k[tensor_row + channel];
            qkv[qkv_row + 2 * channels + channel] = host.v[tensor_row + channel];
        }
    }

    DeviceBuffer d_qkv(qkv.size()), d_out(shape.elements());
    d_qkv.upload(qkv);
    attention_forward_v2(d_out.get(), d_qkv.get(), d_qkv.get() + channels, d_qkv.get() + 2 * channels,
                         shape.batch, shape.seq_len, shape.num_heads, shape.head_size, 3 * channels, nullptr);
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


/**
 * V2 reads Q, K and V with float4 loads, so the row stride and the three base
 * pointers must be multiples of 4 floats. A misaligned call must stop with an
 * error before any load (on real GPUs it would fault or read the wrong data).
 */
TEST(AttentionForwardV2, RejectsMisalignedQkv) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    DeviceBuffer buffer(1024);
    float *base = buffer.get();
    // Row stride not a multiple of 4.
    EXPECT_EXIT(attention_forward_v2(base, base, base, base, 1, 4, 1, 64, 65, nullptr),
                ::testing::ExitedWithCode(1), "multiples of 4 floats");
    // Base pointer of k one float past a 16-byte boundary.
    EXPECT_EXIT(attention_forward_v2(base, base, base + 1, base, 1, 4, 1, 64, 64, nullptr),
                ::testing::ExitedWithCode(1), "multiples of 4 floats");
}

/**
 * V1 keeps the scores of one query in a local array of MAX_T (256) floats, so a
 * longer sequence must stop with an error instead of writing past the array.
 * The check runs before any launch, so no device buffers are needed.
 */
TEST(AttentionForwardV1, RejectsSequenceLongerThanMaxT) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(attention_forward(1, nullptr, nullptr, nullptr, nullptr, 1, 257, 1, 64),
                ::testing::ExitedWithCode(1), "exceeds MAX_T");
}

// ---------------------------------------------------------------------------
// Input validation shared by V1 and V2.
// ---------------------------------------------------------------------------

/**
 * A dimension equal to 0 means there is nothing to compute. Both versions must
 * return without launching a kernel (a grid with 0 blocks is an invalid launch
 * and would leave a CUDA error behind) and without touching the output.
 */
TEST(AttentionForwardInputs, EmptyShapeIsNoOp) {
    constexpr int kSentinelCount = 16;
    const std::vector<float> sentinel(kSentinelCount, 42.0f);
    DeviceBuffer d_out(kSentinelCount), d_qkv(kSentinelCount);
    d_out.upload(sentinel);
    float *out = d_out.get(), *qkv = d_qkv.get();

    const AttentionShape empty_shapes[] = {{0, 4, 1, 64}, {1, 0, 1, 64}, {1, 4, 0, 64}, {1, 4, 1, 0}};
    for (const AttentionShape &shape : empty_shapes) {
        for (const int version : {1, 2})
            attention_forward(version, out, qkv, qkv, qkv, shape.batch, shape.seq_len, shape.num_heads, shape.head_size);
        attention_forward_v2(out, qkv, qkv, qkv, shape.batch, shape.seq_len, shape.num_heads, shape.head_size, 64, nullptr);
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(d_out.download(), sentinel);   // output left untouched
}

/** Negative dimensions are a caller bug: both entry points stop with an error. */
TEST(AttentionForwardInputs, RejectsNegativeDimensions) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(attention_forward(1, nullptr, nullptr, nullptr, nullptr, 1, -4, 1, 64),
                ::testing::ExitedWithCode(1), "must not be negative");
    EXPECT_EXIT(attention_forward(2, nullptr, nullptr, nullptr, nullptr, -1, 4, 1, 64),
                ::testing::ExitedWithCode(1), "must not be negative");
    EXPECT_EXIT(attention_forward_v2(nullptr, nullptr, nullptr, nullptr, 1, 4, -2, 64, 64, nullptr),
                ::testing::ExitedWithCode(1), "must not be negative");
}

// ---------------------------------------------------------------------------
// V1 (one thread per query) launched with the grid-aware block size: the
// shapes below make block_size_for_grid() return a single warp, a mid-size
// block and the occupancy maximum. The output is pre-filled with NaN.
// ---------------------------------------------------------------------------

class AttentionForwardV1Shapes : public ::testing::TestWithParam<AttentionShape> {};

TEST_P(AttentionForwardV1Shapes, MatchesCpuReference) {
    const AttentionShape shape = GetParam();
    const int n = shape.elements();
    std::srand(2468); // NOLINT(cert-msc51-cpp)
    const HostCase host(shape);

    DeviceBuffer d_q(n), d_k(n), d_v(n), d_out(n);
    d_q.upload(host.q);
    d_k.upload(host.k);
    d_v.upload(host.v);
    CUDA_CHECK(cudaMemset(d_out.get(), 0xFF, n * sizeof(float)));  // NaN pattern

    attention_forward(1, d_out.get(), d_q.get(), d_k.get(), d_v.get(),
                      shape.batch, shape.seq_len, shape.num_heads, shape.head_size);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<float> out = d_out.download();
    EXPECT_TRUE(check_tensor(out.data(), host.expected.data(), n, kTolerance, "attention_forward v1"));
}

INSTANTIATE_TEST_SUITE_P(
    GridSizes, AttentionForwardV1Shapes,
    ::testing::Values(
        AttentionShape{1, 5, 1, 64},     // 5 threads: one warp, partial block
        AttentionShape{2, 37, 4, 64},    // 296 threads: smaller than one block per SM
        AttentionShape{16, 256, 12, 64}),// 49,152 threads: enough blocks for the occupancy maximum
    [](const ::testing::TestParamInfo<AttentionShape> &info) {
        const AttentionShape &shape = info.param;
        return "B" + std::to_string(shape.batch) + "_T" + std::to_string(shape.seq_len) +
               "_NH" + std::to_string(shape.num_heads) + "_HS" + std::to_string(shape.head_size);
    });

// ---------------------------------------------------------------------------
// block_size_for_grid() is a pure function, so it is tested with fixed inputs:
// a device with 28 SMs and an occupancy maximum of 768 threads per block.
// ---------------------------------------------------------------------------

/** Reference shape: 4,096 threads on 28 SMs -> 64-thread blocks (64 blocks, >= 2 per SM). */
TEST(BlockSizeForGrid, SmallGridShrinksBlockToFillSms) {
    EXPECT_EQ(block_size_for_grid(768, 4096, 28), 64);
}

/** A grid that already has >= 2 blocks per SM keeps the occupancy maximum. */
TEST(BlockSizeForGrid, LargeGridKeepsMaximumBlock) {
    EXPECT_EQ(block_size_for_grid(768, 1 << 20, 28), 768);
    EXPECT_EQ(block_size_for_grid(768, 768 * 56, 28), 768);   // exactly 2 blocks per SM
}

/** Fewer threads than SMs: the block never goes below one warp. */
TEST(BlockSizeForGrid, TinyGridUsesOneWarp) {
    EXPECT_EQ(block_size_for_grid(768, 5, 28), 32);
    EXPECT_EQ(block_size_for_grid(768, 1, 28), 32);
}

/** Degenerate inputs (no threads, no SMs) return one warp instead of dividing by zero. */
TEST(BlockSizeForGrid, DegenerateInputsReturnOneWarp) {
    EXPECT_EQ(block_size_for_grid(768, 0, 28), 32);
    EXPECT_EQ(block_size_for_grid(768, -10, 28), 32);
    EXPECT_EQ(block_size_for_grid(768, 4096, 0), 32);
}

/** For every grid size the result is a multiple of 32 inside [32, max_block]. */
TEST(BlockSizeForGrid, ResultIsAlwaysAValidBlockSize) {
    for (int total = 1; total <= 200000; total += 997) {
        const int block = block_size_for_grid(768, total, 28);
        EXPECT_EQ(block % 32, 0) << "total " << total;
        EXPECT_GE(block, 32) << "total " << total;
        EXPECT_LE(block, 768) << "total " << total;
    }
}
