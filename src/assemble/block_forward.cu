// Pipeline for one pre-LN transformer block, GPT-2/llm.c style
// (causal self-attention, not a bidirectional/BERT-style encoder):
//
//   LN1 -> QKV projection (cuBLAS) -> attention -> output projection (cuBLAS)
//       -> residual add -> LN2 -> FFN (linear -> GELU -> linear, cuBLAS + gelu kernel)
//       -> residual add
//
// This links against the kernel launcher functions declared in
// project.h. Once you've implemented and validated your optimized kernels
// individually, swap them in here by changing the version argument.
//
// Usage: block_forward [kernel_version] [gpu|cpu] [pipeline_version] [attention_version]
//   kernel_version    kernel version passed to every launcher (default 1)
//   gpu               (default) time the GPU forward pass, then check its output
//                     against the CPU reference chain (the check is not timed)
//   cpu               time the CPU reference chain only (the baseline for speedups)
//   pipeline_version  GPU pipeline implementation (default 0):
//                       0 = base (sequential Stream 0)
//                       1 = async_copy (3 non-blocking streams + cudaMemcpy2DAsync)
//                       2 = qkv_streams (3 concurrent Q/K/V cuBLAS GEMMs, zero copies)
//                       3 = fused (V2 + fused Res1+LN2 kernel + in-place GELU)
//                       4 = mem_reuse (V3 + ping-pong buffers ~10 MB + GELU V2 float4)
//                       5 = strided_qkv (1 big QKV GEMM + strided attention, 0 copies)
//                       6 = cuda_graph (V5 captured into a CUDA Graph on non-blocking stream)
//                       7 = batch_streams (B=8 split into 2 non-blocking streams of B=4)
//   attention_version attention kernel used by the pipeline (default 1;
//                     2 = shared-memory tiling)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"
#include "block_forward/pipeline_common.h"

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// GPU pipeline versions live under src/assemble/block_forward/pipeline_v*.cu
// and are dispatched by `pipeline_version` in main().

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog, int exit_code = 1) {
    std::ostream &os = (exit_code == 0) ? std::cout : std::cerr;
    os << "Usage: " << prog
       << " [kernel_version] [gpu|cpu] [pipeline_version] [attention_version]"
       << " [--ln V] [--gelu V] [--res V] [--attn 1|2] [-h|--help]\n"
       << "  kernel_version    default version for all non-attention ops (1..4, default 1)\n"
       << "  pipeline_version  0=base (default), 1=async_copy, 2=qkv_streams, 3=fused,\n"
       << "                    4=mem_reuse, 5=strided_qkv, 6=cuda_graph, 7=batch_streams\n"
       << "  attention_version 1=naive (default), 2=tiled\n"
       << "  --ln/--gelu/--res/--attn  optional per-op version overrides for ablation studies\n";
    std::exit(exit_code);
}

int main(int argc, char **argv) {
    int pos_count = 0;
    std::string pos[4];
    int ln_override = -1, gelu_override = -1, res_override = -1, attn_override = -1;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage(argv[0], 0);
        } else if (arg == "--ln" && i + 1 < argc) {
            ln_override = std::stoi(argv[++i]);
        } else if (arg == "--gelu" && i + 1 < argc) {
            gelu_override = std::stoi(argv[++i]);
        } else if (arg == "--res" && i + 1 < argc) {
            res_override = std::stoi(argv[++i]);
        } else if (arg == "--attn" && i + 1 < argc) {
            attn_override = std::stoi(argv[++i]);
        } else if (!arg.empty() && arg[0] == '-') {
            usage(argv[0]);
        } else if (pos_count < 4) {
            pos[pos_count++] = arg;
        } else {
            usage(argv[0]);
        }
    }

    const int version = (pos_count > 0) ? std::stoi(pos[0]) : 1;
    std::string device = (pos_count > 1) ? pos[1] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu") usage(argv[0]);
    const int pipeline_version = (pos_count > 2) ? std::stoi(pos[2]) : 0;
    const int attention_arg = (attn_override != -1) ? attn_override
                                                    : ((pos_count > 3) ? std::stoi(pos[3]) : 1);
    if (attention_arg != 1 && attention_arg != 2) usage(argv[0]);
    const auto attention = static_cast<AttentionKernel>(attention_arg);

    KernelConfig cfg = KernelConfig::from_version(version, attention);
    if (ln_override != -1) cfg.layernorm = ln_override;
    if (gelu_override != -1) cfg.gelu = gelu_override;
    if (res_override != -1) cfg.residual = res_override;

    // Keep the pipeline inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(ROWS * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else {
        float *gpu_out = host_alloc(ROWS * C);
        switch (pipeline_version) {
            case 0:
                run_gpu_v0_base(cfg, h, gpu_out);
                break;
            case 1:
                run_gpu_v1_async_copy(cfg, h, gpu_out);
                break;
            case 2:
                run_gpu_v2_qkv_streams(cfg, h, gpu_out);
                break;
            case 3:
                run_gpu_v3_fused(cfg, h, gpu_out);
                break;
            case 4:
                run_gpu_v4_mem_reuse(cfg, h, gpu_out);
                break;
            case 5:
                run_gpu_v5_strided_qkv(cfg, h, gpu_out);
                break;
            case 6:
                run_gpu_v6_cuda_graph(cfg, h, gpu_out);
                break;
            case 7:
                run_gpu_v7_batch_streams(cfg, h, gpu_out);
                break;
            default:
                std::cerr << "Unknown pipeline version " << pipeline_version << std::endl;
                std::free(gpu_out);
                std::free(ref_out);
                free_host_params(h);
                return 1;
        }

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        ok = check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
