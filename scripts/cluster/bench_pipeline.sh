#!/usr/bin/env bash
# Automated correctness check, Release benchmark, and nvprof profiling script
# for block_forward pipeline versions (V0..V7).
#
# Usage:
#   ./scripts/cluster/bench_pipeline.sh [--kernel-version N] [--attention-version 1|2|all] [--runs R]
#                                       [--skip-nvprof] [--skip-metrics] [--nvvp] [--only-check] [-h|--help]
#
# Examples:
#   ./scripts/cluster/bench_pipeline.sh                           # kernel v1, attn v1, 3 runs, nvprof
#   ./scripts/cluster/bench_pipeline.sh -a all --skip-metrics     # kernel v1, attn v1 + v2, fast nvprof
#   ./scripts/cluster/bench_pipeline.sh -k 3 -a 2 --skip-metrics  # best kernels (LN V3 + attn V2), fast nvprof
#   ./scripts/cluster/bench_pipeline.sh -k 3 -a 2 --runs 5 --skip-nvprof
#   ./scripts/cluster/bench_pipeline.sh --nvvp                    # also export .nvvp timeline files
#   ./scripts/cluster/bench_pipeline.sh -a all --only-check       # build with -DCHECK and validate all

# Exit immediately on command failure (-e), undefined variable (-u), or pipe error.
set -euo pipefail
# Force standard C locale so floating-point numbers always use '.' (not ',') in awk/printf.
export LC_ALL=C

# Resolve the repository root relative to this script so it works from any working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

# Default CLI configuration and list of pipeline versions to evaluate.
KERNEL_VER=1
ATTN_VER=1
RUNS=3
RUN_NVPROF=1
RUN_METRICS=1
RUN_NVVP=0
ONLY_CHECK=0
PIPELINES=(0 1 2 3 4 5 6 7)
PIPELINE_NAMES=(
    "v0-base"
    "v1-async_copy"
    "v2-qkv_streams"
    "v3-fused"
    "v4-mem_reuse"
    "v5-strided_qkv"
    "v6-cuda_graph"
    "v7-batch_streams"
)
# Hardware efficiency metrics recommended in README.md + DRAM bandwidth metrics.
NVPROF_METRICS="achieved_occupancy,gld_efficiency,gst_efficiency,dram_utilization,dram_read_throughput,dram_write_throughput"

# Parse optional command-line flags.
while [[ $# -gt 0 ]]; do
    case "$1" in
        --kernel-version|-k)    KERNEL_VER="$2"; shift 2 ;;
        --attention-version|-a) ATTN_VER="$2"; shift 2 ;;
        --runs|-r)              RUNS="$2"; shift 2 ;;
        --skip-nvprof)          RUN_NVPROF=0; shift ;;
        --skip-metrics)         RUN_METRICS=0; shift ;;
        --nvvp)                 RUN_NVVP=1; shift ;;
        --only-check)           ONLY_CHECK=1; shift ;;
        --help|-h)
            sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "${ATTN_VER}" in
    1)   ATTN_VERSIONS=(1) ;;
    2)   ATTN_VERSIONS=(2) ;;
    all) ATTN_VERSIONS=(1 2) ;;
    *)
        echo "Error: --attention-version must be 1, 2, or all, got '${ATTN_VER}'." >&2
        exit 1
        ;;
esac

# Helper: extract the floating-point millisecond value right before "ms/forward pass".
# Works identically for both "CPU: X ms/forward pass" and "GPU (...): X ms/forward pass".
extract_ms() {
    awk '/ms\/forward pass/ {
        for (i = 1; i <= NF; i++) {
            if ($(i + 1) == "ms/forward") { print $i; exit }
        }
    }'
}

# Helper: extract the max abs diff reported by check_tensor() on stdout.
extract_max_diff() {
    awk -F'max abs diff = ' '/max abs diff = / { split($2, a, " "); print a[1]; exit }'
}

# ----------------------------------------------------------------------
# Stage 1: Correctness build with -DCHECK enabled
# Compiles with CUDA_CHECK and PIPELINE_CUBLAS_CHECK active so any API
# error or stream/event misuse aborts immediately.
# ----------------------------------------------------------------------
echo "=== [1/3] Building block_forward with -DCHECK (validation) ==="
cmake -S . -B build-check -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_FLAGS="-DCHECK" -DCMAKE_CXX_FLAGS="-DCHECK"
cmake --build build-check --target block_forward --parallel

# Run each GPU pipeline version once; non-zero exit code from check_tensor() stops the script.
for av in "${ATTN_VERSIONS[@]}"; do
    echo "=== Running correctness checks (kernel v${KERNEL_VER}, attn v${av}) ==="
    for idx in "${!PIPELINES[@]}"; do
        pv="${PIPELINES[$idx]}"
        name="${PIPELINE_NAMES[$idx]}"
        short_name="${name#v*-}"
        out="$(./bin/block_forward "${KERNEL_VER}" gpu "${pv}" "${av}")"
        diff_val="$(printf '%s\n' "${out}" | extract_max_diff)"
        printf "  [PASS] attn v%s | V%s %-14s — max abs diff = %s\n" \
               "${av}" "${pv}" "${short_name}" "${diff_val:-n/a}"
    done
done

# Early exit when the user only wants correctness verification.
if [[ "${ONLY_CHECK}" -eq 1 ]]; then
    echo "Validation complete (--only-check)."
    exit 0
fi

# ----------------------------------------------------------------------
# Stage 2: Clean Release build (NO -DCHECK) for unbiased timings
# Rebuilds bin/block_forward without error-checking overhead before timing.
# ----------------------------------------------------------------------
echo ""
echo "=== [2/3] Building block_forward in Release (benchmark, no -DCHECK) ==="
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target block_forward --parallel

# Create a timestamped output folder and initialize the CSV summary file.
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${ROOT_DIR}/results/k${KERNEL_VER}_a${ATTN_VER}_${TIMESTAMP}"
mkdir -p "${OUT_DIR}"
CSV_FILE="${OUT_DIR}/summary.csv"
echo "pipeline,name,kernel_version,attention_version,runs,avg_ms,min_ms,speedup_vs_cpu,speedup_vs_v0,max_abs_diff,status" > "${CSV_FILE}"

# Measure single-pass CPU reference time once (baseline for global speedup).
echo "=== Measuring CPU baseline ==="
cpu_out="$(./bin/block_forward "${KERNEL_VER}" cpu)"
cpu_ms="$(printf '%s\n' "${cpu_out}" | extract_ms)"
echo "  CPU: ${cpu_ms} ms/forward pass"
echo "cpu,cpu_ref,${KERNEL_VER},${ATTN_VER},1,${cpu_ms},${cpu_ms},1.00,-,0,PASS" >> "${CSV_FILE}"

# Fixed-width ASCII table separator for clean, aligned terminal readability.
TABLE_SEP="+----------------------+------------+------------+----------------+---------------+--------------+--------+"

# Benchmark each selected attention version across all 8 GPU pipelines (RUNS times each).
for av in "${ATTN_VERSIONS[@]}"; do
    attn_label="naive"
    if [[ "${av}" -eq 2 ]]; then
        attn_label="tiled"
    fi

    echo ""
    echo "=== Measuring GPU pipelines (kernel v${KERNEL_VER}, attn v${av} [${attn_label}], ${RUNS} runs each) ==="
    printf "\n%s\n" "${TABLE_SEP}"
    printf "| %-20s | %10s | %10s | %14s | %13s | %12s | %-6s |\n" \
           "Pipeline" "Avg (ms)" "Min (ms)" "Speedup vs CPU" "Speedup vs V0" "Max Diff" "Status"
    printf "%s\n" "${TABLE_SEP}"
    printf "| %-20s | %10s | %10s | %14s | %13s | %12s |  %-5s |\n" \
           "CPU Baseline" "${cpu_ms}" "${cpu_ms}" "1.00x" "-" "-" "PASS"
    printf "%s\n" "${TABLE_SEP}"

    v0_avg=""
    best_avg=""
    best_label=""
    best_sp_cpu=""
    best_sp_v0=""

    for idx in "${!PIPELINES[@]}"; do
        pv="${PIPELINES[$idx]}"
        name="${PIPELINE_NAMES[$idx]}"
        short_name="${name#v*-}"
        label="V${pv}  ${short_name}"
        sum_ms="0"
        min_ms=""
        last_diff="n/a"

        # Repeat each pipeline version RUNS times to measure average and best-case latency.
        for ((r = 1; r <= RUNS; r++)); do
            out="$(./bin/block_forward "${KERNEL_VER}" gpu "${pv}" "${av}")"
            ms="$(printf '%s\n' "${out}" | extract_ms)"
            last_diff="$(printf '%s\n' "${out}" | extract_max_diff)"
            sum_ms="$(awk -v a="${sum_ms}" -v b="${ms}" 'BEGIN { printf "%.6f", a + b }')"
            if [[ -z "${min_ms}" ]] || awk -v m="${ms}" -v cur="${min_ms}" 'BEGIN { exit !(m < cur) }'; then
                min_ms="${ms}"
            fi
        done

        # Compute average, minimum, speedup vs CPU baseline, and speedup vs GPU V0 baseline.
        avg_ms="$(awk -v s="${sum_ms}" -v n="${RUNS}" 'BEGIN { printf "%.4f", s / n }')"
        min_fmt="$(awk -v m="${min_ms}" 'BEGIN { printf "%.4f", m }')"
        if [[ "${pv}" -eq 0 ]]; then
            v0_avg="${avg_ms}"
        fi
        sp_cpu="$(awk -v c="${cpu_ms}" -v g="${avg_ms}" 'BEGIN { printf "%.2f", c / g }')"
        sp_v0="$(awk -v v0="${v0_avg}" -v g="${avg_ms}" 'BEGIN { printf "%.2f", v0 / g }')"

        # Track fastest pipeline for this attention version.
        if [[ -z "${best_avg}" ]] || awk -v a="${avg_ms}" -v b="${best_avg}" 'BEGIN { exit !(a < b) }'; then
            best_avg="${avg_ms}"
            best_label="${label}"
            best_sp_cpu="${sp_cpu}"
            best_sp_v0="${sp_v0}"
        fi

        # Emit aligned row to terminal table and append to CSV for report plots/tables.
        printf "| %-20s | %10s | %10s | %14s | %13s | %12s |  %-5s |\n" \
               "${label}" "${avg_ms}" "${min_fmt}" "${sp_cpu}x" "${sp_v0}x" "${last_diff:-n/a}" "PASS"
        echo "v${pv},${name},${KERNEL_VER},${av},${RUNS},${avg_ms},${min_fmt},${sp_cpu},${sp_v0},${last_diff:-n/a},PASS" >> "${CSV_FILE}"
    done

    printf "%s\n" "${TABLE_SEP}"
    printf "Fastest (attn v%s): %s — %s ms (%sx vs CPU, %sx vs V0)\n" \
           "${av}" "${best_label}" "${best_avg}" "${best_sp_cpu}" "${best_sp_v0}"
done

# ----------------------------------------------------------------------
# Stage 3: nvprof profiling (summary + GPU trace + hardware metrics + optional .nvvp)
# Runs only when nvprof is available in PATH and --skip-nvprof was not set.
# ----------------------------------------------------------------------
if [[ "${RUN_NVPROF}" -eq 1 ]]; then
    echo ""
    if command -v nvprof >/dev/null 2>&1; then
        if [[ "${RUN_METRICS}" -eq 1 ]]; then
            echo "=== [3/3] Collecting nvprof summaries, GPU traces, and hardware metrics ==="
        else
            echo "=== [3/3] Collecting nvprof summaries and GPU traces (--skip-metrics) ==="
        fi
        for av in "${ATTN_VERSIONS[@]}"; do
            for idx in "${!PIPELINES[@]}"; do
                pv="${PIPELINES[$idx]}"
                name="${PIPELINE_NAMES[$idx]}"
                tag="a${av}_v${pv}_${name}"
                # Kernel/memcpy time breakdown summary (% time, avg/min/max per operation).
                nvprof --log-file "${OUT_DIR}/nvprof_${tag}.txt" \
                       ./bin/block_forward "${KERNEL_VER}" gpu "${pv}" "${av}" >/dev/null
                # Detailed timeline trace (Start, Duration, Stream ID) to verify stream overlap.
                nvprof --print-gpu-trace --log-file "${OUT_DIR}/nvprof_trace_${tag}.txt" \
                       ./bin/block_forward "${KERNEL_VER}" gpu "${pv}" "${av}" >/dev/null
                # Hardware efficiency metrics (occupancy, coalescing, DRAM utilization/throughput).
                if [[ "${RUN_METRICS}" -eq 1 ]]; then
                    nvprof --metrics "${NVPROF_METRICS}" \
                           --log-file "${OUT_DIR}/nvprof_metrics_${tag}.txt" \
                           ./bin/block_forward "${KERNEL_VER}" gpu "${pv}" "${av}" >/dev/null
                fi
                # Optional binary timeline file for graphical inspection in NVIDIA Visual Profiler (nvvp).
                if [[ "${RUN_NVVP}" -eq 1 ]]; then
                    nvprof -o "${OUT_DIR}/timeline_${tag}.nvvp" \
                           ./bin/block_forward "${KERNEL_VER}" gpu "${pv}" "${av}" >/dev/null
                fi
                echo "  Saved nvprof logs for attn v${av} | V${pv} (${name})"
            done
        done
    else
        echo "=== [3/3] nvprof not found in PATH — skipping profiling ==="
    fi
fi

echo ""
echo "Results written to: ${OUT_DIR}"
