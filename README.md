# Project 2 - CUDA transformer inference kernels

Computação Paralela 2026/27, NOVA FCT. Authors: Diogo Oliveira and André Nunes.

CUDA implementation of the forward pass of one GPT-2-style transformer block:

1. **Kernels (`src/project/`)**: GELU, residual add, LayerNorm, softmax and causal multi-head attention, each
   with a base version and one or more optimized versions.
2. **Pipeline (`src/assemble/`)**: eight versions of the complete block, which chains the kernels with cuBLAS
   matrix multiplications.

Every version is checked against the CPU reference in `src/reference/`. The analysis and the measurements are in
[docs/report.pdf](docs/report.pdf), the full Quadro M2000 profiling tables and 256-case pipeline matrix are in
[docs/cluster_results.md](docs/cluster_results.md), and the assignment is in [ComPar2627-Project2.pdf](ComPar2627-Project2.pdf).

## Requirements

- NVIDIA GPU
- CUDA Toolkit with cuBLAS
- CMake 3.18 or higher and a C++ compiler
- Google Test, included as a submodule: `git submodule update --init`

Developed and measured on Windows 11 (CUDA 13.5, MSVC 19.52, GeForce RTX 3060) and verified/profiled on the course
Linux cluster (CUDA 11.2, Quadro M2000). The GPU architecture is detected automatically when CMake configures the project.

## Quick start

### Windows

Needs Visual Studio with "Desktop development with C++". One command builds the project, runs every test and
prints a table with the times, which is also saved in `results/`:

```powershell
.\scripts\local\run_all.ps1
```

| Option | Effect |
|--------|--------|
| `-Runs 7` | runs each test 7 times and averages the times (default 3) |
| `-SkipBuild` | uses the executables already in `bin\` |
| `-Filter attention` | only runs the test executables whose name contains `attention` |

If PowerShell refuses to run scripts, use
`powershell -ExecutionPolicy Bypass -File scripts\local\run_all.ps1`.

### Linux / cluster

```sh
./scripts/local/run_all.sh --runs 7     # same as run_all.ps1: build, test and time everything
./scripts/cluster/compile.sh check      # build with CUDA error checking
./scripts/cluster/run_tests.sh          # run the six test suites
./scripts/cluster/bench_pipeline.sh -k 3 -a 2 --runs 7   # time the pipelines with the best kernels
```

| Script in `scripts/cluster/` | Purpose |
|--------|---------|
| `compile.sh [check\|release]` | builds the tests and `block_forward`; use `release` (no error checking) for timings |
| `run_tests.sh [filter] [gtest flags]` | runs the test suites, e.g. `run_tests.sh attention --gtest_filter='*V2*'` |
| `bench_pipeline.sh` | checks, times and profiles (`nvprof`) the pipelines; `--help` lists the options |
| `bench_all.sh` | all tests, kernels and kernel/pipeline combinations, with `nvprof` metrics; slow, see `--help` |
| `fetch_results.sh <ssh_host> <remote_dir>` | copies the results from the cluster to `results/` |

### Manual build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build                         # the six test executables
cmake --build build --target block_forward  # the command-line pipeline
cmake --build build --target attention_scaling  # attention time vs. sequence length
```

Executables are written to `bin/`. `CUDA_CHECK` only checks errors when the code is compiled with `-DCHECK`
(`-DCMAKE_CUDA_FLAGS="-DCHECK" -DCMAKE_CXX_FLAGS="-DCHECK"`).

## Tests

There are 93 tests in six executables. Besides comparing every version with the CPU reference, they cover sizes
that do not fill a `float4`, partial attention tiles, empty inputs and invalid arguments.

```sh
./bin/attention_forward_test                        # one kernel, all versions
./bin/attention_forward_test --gtest_filter='*V2*'  # only V2
./bin/block_forward_test                            # all pipelines
```

The tolerance is 1e-3 for the kernels (1e-4 for the residual add) and 2e-2 for the whole block, where the
floating-point error accumulates. The timed tests print the average time of one launch, measured with `cudaEvent`.

## Kernel versions

The `version` argument of each launcher in `include/project.h` selects the kernel. The best version is in bold.

| Kernel | Versions |
|--------|----------|
| GELU | 1: one thread per element; **2**: `float4` accesses |
| Residual | 1: one thread per element; **2**: `float4` accesses |
| LayerNorm | 1: one thread per row; 2: one warp per row with warp-shuffle reductions; **3**: 2 + `float4` and the row kept in registers; 4: 3 + single-pass mean and variance |
| Softmax | 1: one thread per row; 2: one warp per row with warp-shuffle reductions; **3**: 2 + `float4` and the row kept in registers; 4: 3 + fast-math intrinsics |
| Attention | 1: one thread per query; **2**: shared-memory tiling, one warp per query and online softmax |

Limits: attention V1 needs `T <= MAX_T` (256), and attention V2 needs a head size of 32, 64, 96 or 128. GELU V2
needs 16-byte aligned pointers.

## Pipeline versions

```
./bin/block_forward [kernel_version] [gpu|cpu] [pipeline_version] [attention_version]
```

`--ln`, `--gelu`, `--res` and `--attn` choose the version of one kernel, for example `3 gpu 6 2 --ln 4`.

| Pipeline | Description |
|----------|-------------|
| 0 | sequential baseline, with three copies to split Q, K and V |
| 1 | the three copies run on three streams |
| 2 | three Q/K/V matrix multiplications on three streams, no copies |
| 3 | 2 + fused residual and LayerNorm, in-place GELU |
| 4 | 3 + buffer reuse |
| 5 | one QKV matrix multiplication, and attention reads Q, K and V in place |
| 6 | 5 recorded in a CUDA Graph |
| 7 | 5 with the batch split over two streams |

The defaults are `1 gpu 0 1`. GELU and residual have two versions, so `kernel_version` 3 or 4 uses their V2.

```sh
./bin/block_forward 1 gpu 0 1   # baseline: base kernels, sequential pipeline
./bin/block_forward 3 gpu 6 2   # best kernels with the CUDA Graph pipeline
./bin/block_forward 1 cpu       # CPU reference time
```

The GPU mode times 200 forward passes, without host-device transfers, and then checks the output against the CPU
reference. The model size is `B = 8, T = 128, C = 256, NH = 4, HS = 64`.

## Attention and sequence length

`./bin/attention_scaling` checks and times attention V1 and V2 for `T` from 32 to 1024 and prints CSV
(`version,T,us`). V1 stops at `T = 256`.

## Profiling

Use Nsight Compute on Volta or newer GPUs and `nvprof` on older ones:

```sh
ncu -k regex:attention ./bin/attention_forward_test --gtest_filter='AttentionForward.V2'
nvprof --metrics gld_efficiency,gst_efficiency ./bin/attention_forward_test --gtest_filter='AttentionForward.V2'
```

## Layout

```
include/                 launcher declarations, CPU reference header, block-size helpers (launch_config.h)
src/project/             the five kernels; LayerNorm, softmax and residual keep one file per version
src/assemble/            block_forward.cu (command line) and the cuBLAS linear layer
src/assemble/block_forward/   pipelines V0 to V7 and the kernels they share
src/reference/           CPU reference implementation
test/                    Google Test suites
scripts/                 build, test and benchmark scripts
docs/                    report
```
