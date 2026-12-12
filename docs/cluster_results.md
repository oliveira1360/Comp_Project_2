# Results on the cluster (Quadro M2000)

Extra results for Project 2, CUDA Kernels and Pipeline for a GPT-2 Transformer Block.
Computação Paralela 2026/27, NOVA FCT. Authors: Diogo Oliveira (77474) and André Nunes (77077).

The analysis is in [report.pdf](report.pdf). These tables come from
[bench_all.sh](../scripts/cluster/bench_all.sh), except where another source is given.

---

## Contents
1. [Test environment and summary](#1-test-environment-and-summary)
2. [Kernels: times, block sizes and registers](#2-kernels-times-block-sizes-and-registers)
3. [Kernels: `nvprof` metrics](#3-kernels-nvprof-metrics)
4. [Pipeline: GPU time per operation](#4-pipeline-gpu-time-per-operation)
5. [Effect of each kernel and fastest configurations](#5-effect-of-each-kernel-and-fastest-configurations)
6. [Times of all 256 combinations](#6-times-of-all-256-combinations)
7. [How to reproduce](#7-how-to-reproduce)

---

## 1. Test environment and summary

Except for the standalone kernel timings, all measurements in this document were collected in one run of `./scripts/cluster/bench_all.sh --metrics-mode kernels` on the cluster node `bulbasaur-2`, where users can read the hardware counters (`RmProfilingAdminOnly: 0`).

The standalone kernel timings (the table below and the median, min and speedup columns of Table 2.1) come from `bulbasaur-1`, a node with the same GPU model and CUDA version, and were taken with the GPU warm: an idle Quadro M2000 runs at a lower SM clock (797 MHz at the start, 1227 MHz after warming up), which makes the first kernels look slower. All suites were run back to back nine times, the first two runs were discarded, and the values are the median and the minimum of the other seven.

| Property | Value |
| :--- | :--- |
| **Cluster Node** | `bulbasaur-2` (Linux) |
| **GPU** | NVIDIA Quadro M2000 (Maxwell GM206, `sm_52`, 6 SMs, 4,043 MiB VRAM, ~105 GB/s peak DRAM) |
| **CUDA Toolkit / Driver** | CUDA `11.2.152` (`nvcc -O3 -arch=sm_52`) / Driver `470.256.02` |
| **Profiling Counters** | `nvprof` enabled (`RmProfilingAdminOnly: 0`) |
| **Reference Block Shape** | `B = 8`, `T = 128`, `C = 256`, `NH = 4`, `HS = 64`, `FFN = 1024`, `eps = 1e-5` |
| **Tests (`-DCHECK` build)** | all 93 tests in the 6 suites pass |
| **Timed Runs per Case** | Kernels: 7 Release runs after 2 warm-up runs (`cudaEvent`: 100 launches for GELU/Res/LN, 50 for Softmax, 20 for Attention). Pipeline: 3 Release runs of 200 forward passes |
| **CPU Reference Baseline** | `1393.6567 ms` / forward pass (`./bin/block_forward 1 cpu`) |

### Main results

| Benchmark | Baseline (V1 / V0) | Best Optimized | Speedup | Status |
| :--- | :---: | :---: | :---: | :-: |
| **GELU** (`2^20` floats) | `0.1233 ms` (V1) | `0.1238 ms` (V2) | **1.00×** *(no gain, DRAM-bound)* | PASS |
| **Residual Add** (`2^20` floats) | `0.1819 ms` (V1) | `0.1825 ms` (V2) | **1.00×** *(no gain, DRAM-bound)* | PASS |
| **LayerNorm** (`1024 × 256`) | `0.2249 ms` (V1) | `0.0316 ms` (V3) / `0.0314 ms` (V4) | **7.12× / 7.16×** | PASS |
| **Softmax** (`4096 × 128`) | `1.3062 ms` (V1) | `0.0625 ms` (V3) / `0.0624 ms` (V4) | **20.90× / 20.93×** | PASS |
| **Causal Attention** (`8×128×4×64`) | `11.7680 ms` (V1) | `0.3443 ms` (V2) | **34.18×** | PASS |
| **Causal Attention, longer sequence** (`8×256×4×64`) | `77.3126 ms` (V1) | `1.2336 ms` (V2) | **62.7×** *(largest kernel gain)* | PASS |
| **End-to-End Block (256 cases)** | `14.3124 ms` (`V0`, all V1) | **`1.7414 ms`** (`V7 batch_streams`, best kernels) | **8.22× vs V0 / 800.31× vs CPU** | **256/256 PASS** |

---

## 2. Kernels: times, block sizes and registers

The launchers choose the block size with `occupancy_block_size` and `block_size_for_grid`, in `include/launch_config.h`. The exception is attention V2, which always uses 256 threads (8 warps) because the tiling depends on it.

### Table 2.1: All kernel versions

| Kernel | Ver | Shape | Median (ms) | Min (ms) | Speedup vs V1 | `nvprof` GPU Avg | Max Abs Diff | Grid × Block *(Occupancy API)* | Regs | `cmem[0]` / `[2]` | Stack / Spills | Dyn. SMem | Status |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **GELU** | **V1** | `1,048,576` | **0.1233** | **0.1232** | **1.00×** | 206.62 µs | `2.38e-07` | `(1024,1,1) × 1024` | 9 | 340B / 28B | `0B` / `0B` | `0B` | PASS |
| **GELU** | V2 | `1,048,576` | 0.1238 | 0.1237 | 1.00× | 132.56 µs | `2.38e-07` | `(256,1,1) × 1024` | 15 | 340B / 28B | `0B` / `0B` | `0B` | PASS |
| **Residual** | **V1** | `1,048,576` | **0.1819** | **0.1818** | **1.00×** | 194.20 µs | `0` | `(1024,1,1) × 1024` | 8 | 348B / 0B | `0B` / `0B` | `0B` | PASS |
| **Residual** | V2 | `1,048,576` | 0.1825 | 0.1824 | 1.00× | 194.63 µs | `0` | `(256,1,1) × 1024` | 20 | 348B / 0B | `0B` / `0B` | `0B` | PASS |
| **LayerNorm** | V1 | `1024 × 256` | 0.2249 | 0.2249 | 1.00× | 332.97 µs | `7.15e-07` | `(16,1,1) × 64` | 31 | 364B / 24B | `0B` / `0B` | `0B` | PASS |
| **LayerNorm** | V2 | `1024 × 256` | 0.0461 | 0.0460 | 4.88× | 59.22 µs | `1.19e-06` | `(32,1,1) × 1024` | 31 | 364B / 16B | `0B` / `0B` | `0B` | PASS |
| **LayerNorm** | V3 | `1024 × 256` | 0.0316 | 0.0315 | 7.12× | 34.93 µs | `1.43e-06` | `(32,1,1) × 1024` | 32 | 364B / 12B | `0B` / `0B` | `0B` | PASS |
| **LayerNorm** | **V4** | `1024 × 256` | **0.0314** | **0.0314** | **7.16×** | 34.61 µs | `1.43e-06` | `(32,1,1) × 1024` | 32 | 364B / 12B | `0B` / `0B` | `0B` | PASS |
| **Softmax** | V1 | `4096 × 128` | 1.3062 | 1.3015 | 1.00× | 1,290.1 µs | `1.49e-08` | `(13,1,1) × 320` | 27 | 344B / 24B | `0B` / `0B` | `0B` | PASS |
| **Softmax** | V2 | `4096 × 128` | 0.0646 | 0.0645 | 20.22× | 90.75 µs | `4.10e-08` | `(128,1,1) × 1024` | 26 | 344B / 28B | `0B` / `0B` | `0B` | PASS |
| **Softmax** | V3 | `4096 × 128` | 0.0625 | 0.0624 | 20.90× | 67.27 µs | `4.10e-08` | `(128,1,1) × 1024` | 18 | 344B / 24B | `0B` / `0B` | `0B` | PASS |
| **Softmax** | **V4** | `4096 × 128` | **0.0624** | **0.0624** | **20.93×** | 67.03 µs | `3.73e-08` | `(128,1,1) × 1024` | 17 | 344B / 4B | `0B` / `0B` | `0B` | PASS |
| **Attention** | V1 | `8×128×4×64` | 11.7680 | 11.7668 | 1.00× | 11,899 µs | `1.79e-07` | `(13,1,1) × 320` | 32 | 368B / 36B | **`1024B`** / `0B` | `0B` | PASS |
| **Attention** | **V2** | `8×128×4×64` | **0.3443** | **0.3439** | **34.18×** | 349.81 µs | `1.79e-07` | `(16,4,8) × 256` | 32 | 368B / 24B | `0B` / `0B` | `18.25 KB` | PASS |

*(The `nvprof` GPU Avg column comes from the profiling run on `bulbasaur-2`, without the warm-up runs, so it can be higher than the `cudaEvent` times; the largest difference is GELU V1, the first kernel profiled.)*

### Table 2.2: Attention speed-up and sequence length

Median of 3 runs of `./bin/attention_scaling` on `bulbasaur-1` (`B = 8`, `NH = 4`, `HS = 64`; every output checked against the CPU reference). The gain of V2 grows with `T` up to **62.7×** at `T = 256`, the longest sequence V1 supports.

| `T` | V1 (ms) | V2 (ms) | Speedup |
| :-: | :-: | :-: | :-: |
| 32 | 0.97 | 0.0411 | 23.5× |
| 64 | 3.05 | 0.1076 | 28.4× |
| 128 | 11.58 | 0.3457 | 33.5× |
| **256** | 77.31 | 1.2336 | **62.7×** |
| 512 | — *(limit of V1: 256)* | 4.6728 | — |
| 1024 | — *(limit of V1: 256)* | 18.2893 | — |

### Table 2.3: Pipeline kernels and attention V2 for each head size

| Kernel / Template Instance | Grid × Block *(in V5)* | `nvprof` First Launch | Regs | `cmem[0]` / `[2]` | Stack Frame | Spill Loads / Stores |
| :--- | :---: | :---: | :-: | :-: | :-: | :-: |
| `fused_residual_layernorm_kernel` *(V3–V7)* | `(32,1,1) × 1024` | 59.81 µs | 32 | 380B / 12B | `0B` | `0B` / `0B` |
| `attention_strided_qkv_naive_kernel` *(V5–V7, ATTN=1)* | `(13,1,1) × 320` | 12.86 ms | 40 | 352B / 32B | **`1024B`** | `0B` / `0B` |
| `attention_forward_kernel_v2<HS=32>` | — | — | 32 | 368B / 24B | `0B` | `0B` / `0B` |
| `attention_forward_kernel_v2<HS=64>` *(ref)* | `(16,4,8) × 256` | 353.34 µs | 32 | 368B / 24B | `0B` | `0B` / `0B` |
| `attention_forward_kernel_v2<HS=96>` | — | — | 32 | 368B / 24B | `0B` | `0B` / `0B` |
| `attention_forward_kernel_v2<HS=128>` | — | — | 40 | 368B / 24B | `0B` | `0B` / `0B` |

The occupancy API chooses 1024 threads per block on this GPU. When that would give fewer than two blocks per SM, `block_size_for_grid` uses smaller blocks: 64 threads for LayerNorm V1 (16 blocks) and 320 for softmax V1 and both naive attention kernels (13 blocks).

---

## 3. Kernels: `nvprof` metrics

Collected with `nvprof --metrics` for the 14 kernel versions.

### Table 3.1: Coalescing and memory throughput

| Kernel | Ver | `gld_eff` | `gst_eff` | `gld_tx/req` | `gst_tx/req` | DRAM Util. | DRAM Read | DRAM Write | DRAM Total | L2 Read | L2 Write |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **GELU** | V1 | 100.00% | 100.00% | 16.00 | 4.00 | Mid (5) | 25.31 GB/s | 25.08 GB/s | 50.39 GB/s | 25.32 GB/s | 25.31 GB/s |
| **GELU** | V2 | 100.00% | 100.00% | 64.00 | 16.00 | Mid (6) | 29.31 GB/s | 28.97 GB/s | **58.28 GB/s** | 29.33 GB/s | 29.30 GB/s |
| **Residual** | V1 | 100.00% | 100.00% | 16.00 | 4.00 | **High (7)** | 40.27 GB/s | 19.92 GB/s | **60.18 GB/s** | 40.27 GB/s | 20.13 GB/s |
| **Residual** | V2 | 100.00% | 100.00% | 64.00 | 16.00 | Mid (6) | 40.13 GB/s | 19.80 GB/s | 59.93 GB/s | 40.13 GB/s | 20.06 GB/s |
| **LayerNorm** | V1 | **12.50%** | **12.50%** | 16.00 | 32.00 | Low (2) | 8.21 GB/s | 2.87 GB/s | 11.08 GB/s | 72.36 GB/s | 23.62 GB/s |
| **LayerNorm** | V2 | **100.00%** | **100.00%** | 16.00 | 4.00 | Low (3) | 17.54 GB/s | 14.48 GB/s | 32.03 GB/s | 75.81 GB/s | 15.15 GB/s |
| **LayerNorm** | V3 | 100.00% | 100.00% | 64.00 | 16.00 | Mid (5) | 27.73 GB/s | 26.39 GB/s | **54.12 GB/s** | **29.40 GB/s** | 27.66 GB/s |
| **LayerNorm** | V4 | 100.00% | 100.00% | 64.00 | 16.00 | Mid (5) | 28.09 GB/s | 26.31 GB/s | **54.40 GB/s** | **29.60 GB/s** | 28.00 GB/s |
| **Softmax** | V1 | **12.50%** | **12.50%** | 16.00 | 32.00 | Low (2) | 12.12 GB/s | 8.70 GB/s | 20.82 GB/s | 32.58 GB/s | 21.78 GB/s |
| **Softmax** | V2 | **100.00%** | **100.00%** | 16.00 | 4.00 | Mid (5) | 22.56 GB/s | 22.07 GB/s | 44.63 GB/s | 67.71 GB/s | 22.56 GB/s |
| **Softmax** | V3 | 100.00% | 100.00% | 64.00 | 16.00 | Mid (6) | 28.92 GB/s | 28.13 GB/s | **57.05 GB/s** | **28.96 GB/s** | 28.92 GB/s |
| **Softmax** | V4 | 100.00% | 100.00% | 64.00 | 16.00 | Mid (6) | 29.09 GB/s | 28.31 GB/s | **57.40 GB/s** | **29.12 GB/s** | 29.08 GB/s |
| **Attention** | V1 | **12.50%** | **12.50%** | 14.00 | 25.88 | Low (2) | 4.54 GB/s | 5.91 GB/s | 10.45 GB/s | 88.62 GB/s | 43.46 GB/s |
| **Attention** | V2 | **100.00%** | **100.00%** | 64.00 | 4.00 | Low (2) | 8.47 GB/s | 2.93 GB/s | 11.40 GB/s | 45.33 GB/s | **2.82 GB/s** |

`tx/req` is the number of memory transactions per request. On this GPU a coalesced store of one `float` per lane takes 4 transactions of 32 B and a `float4` store takes 16. The uncoalesced stores of V1 take 32, one per lane.

### Table 3.2: Occupancy, stall reasons and local memory

| Kernel | Ver | Achieved Occupancy | `stall_memory_dep` | `stall_exec_dep` | `stall_sync` | `local_load_tx` | `local_store_tx` | Primary Limiter |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **GELU** | V1 | 79.75% | 46.50% | 18.58% | 0.00% | 0 | 0 | Memory + `tanhf` ALU |
| **GELU** | V2 | 77.41% | 54.23% | 14.46% | 0.00% | 0 | 0 | DRAM bandwidth (~58 GB/s) |
| **Residual** | V1 | 80.51% | 84.51% | 7.56% | 0.00% | 0 | 0 | DRAM bandwidth (~60 GB/s) |
| **Residual** | V2 | 75.80% | 72.83% | 1.73% | 0.00% | 0 | 0 | DRAM bandwidth (~60 GB/s) |
| **LayerNorm** | V1 | **8.25%** | 73.87% | 15.05% | 0.00% | 0 | 0 | Uncoalesced + SM starvation |
| **LayerNorm** | V2 | **90.14%** | 72.30% | 9.16% | 0.00% | 0 | 0 | Repeated L2 reads (3 passes) |
| **LayerNorm** | V3 | 85.68% | 72.11% | 9.39% | 0.00% | 0 | 0 | DRAM bandwidth (~54 GB/s) |
| **LayerNorm** | V4 | 85.96% | 79.21% | 5.60% | 0.00% | 0 | 0 | DRAM bandwidth (~54 GB/s) |
| **Softmax** | V1 | **33.55%** | 86.95% | 7.35% | 0.00% | 0 | 0 | Uncoalesced + low occupancy |
| **Softmax** | V2 | **86.84%** | 44.25% | 18.76% | 0.00% | 0 | 0 | Repeated L2 reads (3 passes) |
| **Softmax** | V3 | 76.46% | 54.94% | 15.03% | 0.00% | 0 | 0 | DRAM bandwidth (~57 GB/s) |
| **Softmax** | V4 | 75.93% | 57.86% | 14.88% | 0.00% | 0 | 0 | DRAM bandwidth (~57 GB/s) |
| **Attention** | V1 | **24.29%** | **92.94%** | 4.86% | 0.00% | **210,944** | **112,640** | `scores[256]` in local memory + redundant K/V loads |
| **Attention** | V2 | **60.23%** | **7.94%** | **64.62%** | 9.02% | **0** | **0** | Compute / FMA dependency (tiled in SMem) |

### What the metrics show
- **Attention:** V1 keeps `float scores[256]` on the stack of each thread (1024 B), which is in local memory. V2 does not store the scores, so the local memory transactions go from 323,584 to 0. Its accesses are coalesced (load efficiency goes from 12.5% to 100%), and the stalls waiting for memory drop from 93% to 8%. V2 now waits mostly for its own arithmetic (65% of the stalls).
- **LayerNorm and softmax:** with one warp per row (V2), occupancy goes from 8% to 90% in LayerNorm and from 34% to 87% in softmax, and the accesses become coalesced. V3 keeps the row in registers, without spills, and reads it only once. The L2 read throughput falls from 76 to 29 GB/s (LayerNorm) and from 68 to 29 GB/s (softmax), and the DRAM throughput reaches 54 and 57 GB/s.
- **V4 of LayerNorm and softmax:** less than 1% faster than V3. V3 already reads each row once and its DRAM throughput is close to the highest we measured (60 GB/s, in the residual kernel), so doing less arithmetic does not help. We use LayerNorm V3 because computing the variance as `E[x^2] - E[x]^2` loses precision.
- **GELU and residual:** V1 already has 100% load and store efficiency, so `float4` has nothing to improve. With the GPU warm, both versions take the same time. GELU V1 has a lower DRAM throughput than V2 in Table 3.1 (50 against 58 GB/s) because that run had no warm-up.

---

## 4. Pipeline: GPU time per operation

### Table 4.1: Share of the GPU time of each operation (201 passes, the first is a warm-up)

| Operation / Kernel | `V0` All V1 *(14.31 ms)* | `V0` Best LN3 *(2.02 ms)* | `V5` Strided *(1.90 ms)* | `V6` CUDA Graph *(1.90 ms)* | `V7` Batch Streams *(1.74 ms)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **cuBLAS SGEMMs** (`sgemm_128x128x8_NT_vec`) | 8.67% *(308.8 µs)* | 63.75% *(322.7 µs)* | 67.42% *(321.8 µs)* | 67.42% *(321.5 µs)* | **69.75%** *(239.1 µs)* |
| **Attention** (V1 naive / V2 tiled) | **85.90%** *(12,239 µs)* | 17.89% *(362.3 µs)* | 19.02% *(363.1 µs)* | 18.93% *(361.2 µs)* | 16.77% *(229.9 µs)* |
| **GELU** (V1 / V2 `float4`) | 0.97% *(138.4 µs)* | 6.02% *(121.9 µs)* | 6.38% *(121.9 µs)* | 6.44% *(122.8 µs)* | 6.01% *(82.3 µs)* |
| **Q/K/V D2D Copies** (`cudaMemcpy2D`) | 0.68% *(32.5 µs ×3)* | 4.83% *(32.6 µs ×3)* | **0.00%** *(eliminated)* | **0.00%** *(eliminated)* | **0.00%** *(eliminated)* |
| **Fused Res1 + LN2** (`float4`) | — | — | 3.14% *(60.0 µs)* | 3.14% *(59.9 µs)* | 3.32% *(45.5 µs)* |
| **Residual** (V1 / V2 `float4`) | 0.63% *(44.8 µs ×2)* | 4.35% *(44.0 µs ×2)* | 2.28% *(43.5 µs ×1)* | 2.35% *(44.8 µs ×1)* | 2.60% *(35.6 µs ×1)* |
| **LayerNorm** (V1 / V3 `float4`) | 3.13% *(222.9 µs ×2)* | 3.06% *(31.0 µs ×2)* | 1.63% *(31.2 µs ×1)* | 1.61% *(30.7 µs ×1)* | 1.48% *(20.2 µs ×1)* |
| **H2D / D2H Transfers** *(setup + check)* | 0.01% | 0.11% | 0.11% | 0.11% | 0.09% |

V7 is 8.1% faster than V6 on this GPU (1.7414 against 1.8943 ms). It splits the batch into two halves (`B = 4`) on two streams, so kernels of the two halves run at the same time. V6 only saves launch overhead, which is small in a pass of 1.9 ms. Section 3.1 of the report compares the timelines.

---

## 5. Effect of each kernel and fastest configurations

### Table 5.1: Changing one kernel at a time

| Description | Config Tag | `V0` base (ms) | `V0` vs Base | `V5` strided (ms) | `V6` graph (ms) | `V7` batch (ms) | `V7` vs `V0` Base | `V7` vs CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All V1 baseline | `ln1_gelu1_res1_attn1` | 14.3124 | 1.00× | 14.5989 | 14.6599 | 12.2252 | 1.17× | 114.00× |
| Only LayerNorm V2 | `ln2_gelu1_res1_attn1` | 13.7597 | 1.04× | 14.4990 | 14.5039 | 11.6654 | 1.23× | 119.47× |
| Only LayerNorm V3 | `ln3_gelu1_res1_attn1` | 13.7104 | 1.04× | 14.5222 | 14.5069 | 11.7367 | 1.22× | 118.74× |
| Only LayerNorm V4 | `ln4_gelu1_res1_attn1` | 13.7266 | 1.04× | 14.5430 | 14.5350 | 11.7201 | 1.22× | 118.91× |
| Only GELU V2 | `ln1_gelu2_res1_attn1` | 14.0752 | 1.02× | 14.6401 | 14.6252 | 11.9097 | 1.20× | 117.02× |
| Only Residual V2 | `ln1_gelu1_res2_attn1` | 14.0767 | 1.02× | 14.5948 | 14.6125 | 12.1763 | 1.18× | 114.46× |
| Only Attention V2 | `ln1_gelu1_res1_attn2` | 2.3349 | 6.13× | 2.0820 | 2.0844 | 1.8806 | 7.61× | 741.07× |
| **Best combined (LN V3)** | **`ln3_gelu2_res2_attn2`** | **2.0151** | **7.10×** | 1.9016 | 1.9017 | **1.7414** | **8.22×** | **800.31×** |
| **Best combined (LN V4)** | **`ln4_gelu2_res2_attn2`** | 2.0453 | 7.00× | **1.8984** | **1.8943** | **1.7414** | **8.22×** | **800.31×** |

### Table 5.2: The 10 fastest configurations

| Rank | Config `(LN, GELU, RES, ATTN)` | Pipeline | Avg (ms) | Min (ms) | Speedup vs CPU | Speedup vs `V0` Base | Max Abs Diff | Status |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :-: |
| **1** | **`ln4_gelu2_res2_attn2`** | **`v7-batch_streams`** | **1.7414** | **1.7380** | **800.31×** | **8.22×** | `4.53e-06` | PASS |
| **2** | **`ln3_gelu2_res2_attn2`** | **`v7-batch_streams`** | **1.7414** | **1.7387** | **800.31×** | **8.22×** | `5.25e-06` | PASS |
| 3 | `ln4_gelu2_res1_attn2` | `v7-batch_streams` | 1.7451 | 1.7412 | 798.61× | 8.20× | `4.53e-06` | PASS |
| 4 | `ln3_gelu2_res1_attn2` | `v7-batch_streams` | 1.7476 | 1.7402 | 797.47× | 8.19× | `5.25e-06` | PASS |
| 5 | `ln2_gelu2_res1_attn2` | `v7-batch_streams` | 1.7517 | 1.7472 | 795.60× | 8.17× | `4.77e-06` | PASS |
| 6 | `ln2_gelu2_res2_attn2` | `v7-batch_streams` | 1.7545 | 1.7461 | 794.33× | 8.16× | `4.77e-06` | PASS |
| 7 | `ln3_gelu1_res1_attn2` | `v7-batch_streams` | 1.7573 | 1.7538 | 793.07× | 8.14× | `5.25e-06` | PASS |
| 8 | `ln2_gelu1_res1_attn2` | `v7-batch_streams` | 1.7577 | 1.7534 | 792.89× | 8.14× | `4.77e-06` | PASS |
| 9 | `ln4_gelu1_res1_attn2` | `v7-batch_streams` | 1.7623 | 1.7528 | 790.82× | 8.12× | `4.53e-06` | PASS |
| 10 | `ln4_gelu1_res2_attn2` | `v7-batch_streams` | 1.7666 | 1.7614 | 788.89× | 8.10× | `4.53e-06` | PASS |

---

## 6. Times of all 256 combinations

All 256 combinations (`LN ∈ {1,2,3,4} × GELU ∈ {1,2} × RES ∈ {1,2} × ATTN ∈ {1,2} × Pipeline ∈ {V0..V7}`) match the CPU reference (`max abs diff ≤ 5.25e-06`, tolerance `2e-2`). Each cell is the average time of one forward pass in ms, over 3 runs of 200 passes.

### Table 6.1: Attention V1

| Config `(LN,G,R,A)` | V0 base | V1 async | V2 qkv_str | V3 fused | V4 mem_r | V5 strided | V6 graph | V7 batch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`(1,1,1,1)`** *(all V1 base)* | 14.3124 | 14.0600 | 13.9965 | 13.8159 | 13.8397 | 14.5989 | 14.6599 | 12.2252 |
| `(1,1,2,1)` *(only Res V2)* | 14.0767 | 14.0726 | 13.9977 | 13.7849 | 13.8131 | 14.5948 | 14.6125 | 12.1763 |
| `(1,2,1,1)` *(only GELU V2)* | 14.0752 | 14.0701 | 13.9929 | 13.8164 | 13.8336 | 14.6401 | 14.6252 | 11.9097 |
| `(1,2,2,1)` | 14.0823 | 14.0872 | 13.9771 | 13.7845 | 13.8463 | 14.6211 | 14.6182 | 12.0729 |
| `(2,1,1,1)` *(only LN V2)* | 13.7597 | 13.7410 | 13.6766 | 13.6298 | 13.6622 | 14.4990 | 14.5039 | **11.6654** |
| `(2,1,2,1)` | 13.7319 | 13.7606 | 13.6870 | 13.6188 | 13.6606 | 14.4824 | 14.4794 | 11.8118 |
| `(2,2,1,1)` | 13.7539 | 13.7450 | 13.6788 | 13.6423 | 13.6581 | 14.4745 | 14.4867 | 11.7463 |
| `(2,2,2,1)` | 13.7522 | 13.7594 | 13.6809 | 13.6494 | 13.6589 | 14.4752 | 14.4835 | 11.7368 |
| `(3,1,1,1)` *(only LN V3)* | 13.7104 | 13.7083 | 13.5709 | 13.5641 | 13.6439 | 14.5222 | 14.5069 | 11.7367 |
| `(3,1,2,1)` | 13.7233 | 13.7153 | 13.6227 | 13.6262 | 13.6734 | 14.5126 | 14.5025 | 11.6997 |
| `(3,2,1,1)` | 13.7027 | 13.7359 | 13.6325 | 13.6229 | 13.6584 | 14.4948 | 14.5171 | 11.6847 |
| `(3,2,2,1)` | 13.7225 | 13.7341 | 13.6338 | 13.5840 | 13.6597 | 14.5117 | 14.5364 | 11.7678 |
| `(4,1,1,1)` *(only LN V4)* | 13.7266 | 13.7352 | 13.6596 | 13.6250 | 13.6648 | 14.5430 | 14.5350 | 11.7201 |
| `(4,1,2,1)` | 13.7368 | 13.7422 | 13.6252 | 13.6732 | 13.6816 | 14.5307 | 14.5327 | 11.7264 |
| `(4,2,1,1)` | 13.7446 | 13.7267 | 13.6461 | 13.5886 | 13.6642 | 14.5207 | 14.5268 | 11.6984 |
| `(4,2,2,1)` | 13.7298 | 13.7291 | 13.5953 | 13.6435 | 13.6303 | 14.5305 | 14.5188 | 11.7249 |

### Table 6.2: Attention V2

| Config `(LN,G,R,A)` | V0 base | V1 async | V2 qkv_str | V3 fused | V4 mem_r | V5 strided | V6 graph | V7 batch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`(1,1,1,2)`** *(only Attn V2)* | 2.3349 | 2.3640 | 2.2716 | 2.1006 | 2.1061 | 2.0820 | 2.0844 | 1.8806 |
| `(1,1,2,2)` | 2.3497 | 2.3621 | 2.2687 | 2.0930 | 2.0902 | 2.0733 | 2.0708 | 1.8749 |
| `(1,2,1,2)` | 2.3336 | 2.3591 | 2.2685 | 2.0881 | 2.0898 | 2.0691 | 2.0686 | 1.8848 |
| `(1,2,2,2)` | 2.3381 | 2.3733 | 2.2644 | 2.0847 | 2.0839 | 2.0805 | 2.0679 | 1.8833 |
| `(2,1,1,2)` | 2.0473 | 2.0862 | 1.9787 | 1.9413 | 1.9444 | 1.9166 | 1.9174 | 1.7577 |
| `(2,1,2,2)` | 2.0615 | 2.0805 | 1.9797 | 1.9363 | 1.9416 | 1.9274 | 1.9203 | 1.7698 |
| `(2,2,1,2)` | 2.0598 | 2.0805 | 1.9728 | 1.9385 | 1.9397 | 1.9197 | 1.9199 | 1.7517 |
| `(2,2,2,2)` | 2.0617 | 2.0824 | 1.9845 | 1.9419 | 1.9359 | 1.9113 | 1.9143 | 1.7545 |
| `(3,1,1,2)` | 2.0246 | 2.0505 | 1.9459 | 1.9203 | 1.9221 | 1.9103 | 1.9026 | 1.7573 |
| `(3,1,2,2)` | 2.0308 | 2.0491 | 1.9522 | 1.9250 | 1.9197 | 1.9071 | 1.9015 | 1.7674 |
| `(3,2,1,2)` | 2.0217 | 2.0468 | 1.9407 | 1.9149 | 1.9214 | 1.8976 | 1.9076 | 1.7476 |
| **`(3,2,2,2)`** *(best LN V3)* | **2.0151** | 2.0662 | 1.9460 | 1.9203 | 1.9212 | 1.9016 | 1.9017 | **1.7414** |
| `(4,1,1,2)` | 2.0243 | 2.0572 | 1.9453 | 1.9184 | 1.9258 | 1.9034 | 1.9016 | 1.7623 |
| `(4,1,2,2)` | 2.0226 | 2.0494 | 1.9528 | 1.9360 | 1.9242 | 1.9120 | 1.9065 | 1.7666 |
| `(4,2,1,2)` | 2.0342 | 2.0504 | 1.9439 | 1.9161 | 1.9144 | 1.9029 | 1.8983 | 1.7451 |
| **`(4,2,2,2)`** *(best LN V4)* | 2.0453 | 2.0487 | 1.9504 | 1.9272 | 1.9185 | 1.8984 | **1.8943** | **1.7414** |

The fastest time (1.7414 ms) is the same with LayerNorm V3 and V4, both with V7 and V2 of the other kernels.

---

## 7. How to reproduce

Run all tests, metrics and the 256 combinations on a node where the hardware counters are enabled, such as `bulbasaur-2`:

```bash
nohup ./scripts/cluster/bench_all.sh --metrics-mode kernels > bench_all.log 2>&1 &
tail -f bench_all.log
```

For the kernel times with the GPU warm, run the suites back to back and ignore the first two runs:

```bash
for run in 1 2 3 4 5 6 7 8 9; do
    for suite in gelu residual layernorm softmax attention; do
        ./bin/${suite}_forward_test --gtest_filter='*Forward.V?:Gelu.V?'
    done
done
```

Then copy the results of `bench_all.sh` to your computer:

```bash
./scripts/cluster/fetch_results.sh
```
