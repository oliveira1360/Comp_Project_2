#!/usr/bin/env bash
# Exhaustive cluster validation, Release benchmark, ptxas resource report,
# NVIDIA Occupancy block-size trace, and nvprof hardware-metrics suite covering:
#   1. All 6 Google Test suites with -DCHECK enabled (correctness gate).
#   2. All versions of all 5 standalone kernels (GELU, Residual, LayerNorm, Softmax, Attention).
#   3. Full Cartesian matrix across all 32 kernel combinations x 8 pipelines (V0..V7) = 256 cases:
#        LN in {1..4} x GELU in {1..2} x RES in {1..2} x ATTN in {1..2}
#      (clean timings for all 256 cases; nvprof summary/trace on the 9 key/ablation configs).
#
# Usage:
#   ./scripts/cluster/bench_all.sh [options]
#
# Options:
#   -r, --runs N               Timed runs per kernel/pipeline case (default: 3)
#   --metrics-mode MODE        Hardware metrics scope (requires RmProfilingAdminOnly=0):
#                                none    - no --metrics (~40-50 min with -r 3, ~30 min with -r 2)
#                                kernels - --metrics on all 14 standalone kernels only (~45-55 min)
#                                key     - (default) all 14 kernels + 12 key pipelines (~1.5-2 h)
#                                all     - all 14 kernels + all 256 pipeline cases (very long!)
#   --all-metrics              Shortcut for --metrics-mode all
#   --skip-metrics             Shortcut for --metrics-mode none
#   --skip-nvprof              Skip all nvprof profiling (timings + ptxas only, ~8-10 min)
#   --only-kernels             Run only Stage 1-3 (standalone kernels)
#   --only-pipeline            Run only Stage 1-2 + Stage 4 (pipeline ablation matrix)
#   --only-check               Run only Stage 1 (-DCHECK build + all Google Tests)
#   --nvvp                     Also export .nvvp timeline files for nvvp GUI
#   -h, --help                 Show this help message and exit
#
# Examples:
#   ./scripts/cluster/bench_all.sh                          # full benchmark + key metrics (~25-35 min)
#   ./scripts/cluster/bench_all.sh --all-metrics            # exhaustive metrics everywhere (run in tmux/nohup!)
#   ./scripts/cluster/bench_all.sh --only-kernels           # all 14 kernel versions + full metrics (~2-3 min)
#   ./scripts/cluster/bench_all.sh --skip-metrics           # all timings + nvprof summary/trace (~12-15 min)

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

RUNS=3
METRICS_MODE="key"
RUN_NVPROF=1
RUN_KERNELS=1
RUN_PIPELINE=1
ONLY_CHECK=0
RUN_NVVP=0

usage() {
    sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--runs)        RUNS="$2"; shift 2 ;;
        --metrics-mode)   METRICS_MODE="$2"; shift 2 ;;
        --all-metrics)    METRICS_MODE="all"; shift ;;
        --skip-metrics)   METRICS_MODE="none"; shift ;;
        --skip-nvprof)    RUN_NVPROF=0; METRICS_MODE="none"; shift ;;
        --only-kernels)   RUN_KERNELS=1; RUN_PIPELINE=0; shift ;;
        --only-pipeline)  RUN_KERNELS=0; RUN_PIPELINE=1; shift ;;
        --only-check)     ONLY_CHECK=1; shift ;;
        --nvvp)           RUN_NVVP=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)
            echo "Unknown argument: '$1' (use -h for help)" >&2
            exit 1
            ;;
    esac
done

case "${METRICS_MODE}" in
    none|kernels|key|all) ;;
    *)
        echo "Error: --metrics-mode must be none, kernels, key, or all (got '${METRICS_MODE}')." >&2
        exit 1
        ;;
esac

# Comprehensive Maxwell (sm_52) hardware efficiency, throughput, stall, and spill metrics.
NVPROF_METRICS="achieved_occupancy,gld_efficiency,gst_efficiency"
NVPROF_METRICS="${NVPROF_METRICS},gld_transactions_per_request,gst_transactions_per_request"
NVPROF_METRICS="${NVPROF_METRICS},dram_utilization,dram_read_throughput,dram_write_throughput"
NVPROF_METRICS="${NVPROF_METRICS},l2_read_throughput,l2_write_throughput"
NVPROF_METRICS="${NVPROF_METRICS},stall_memory_dependency,stall_exec_dependency,stall_sync"
NVPROF_METRICS="${NVPROF_METRICS},local_load_transactions,local_store_transactions"

# Extract timing from either "version X: 0.1234 ms/launch" or "GPU (...): 2.3456 ms/forward pass".
extract_ms() {
    awk '/ms\/(launch|forward pass)/ {
        for (i = 1; i <= NF; i++) {
            if ($(i + 1) ~ /^ms\/(launch|forward)/) { print $i; exit }
        }
    }'
}

extract_max_diff() {
    awk -F'max abs diff = ' '/max abs diff = / { split($2, a, " "); print a[1]; exit }'
}

# Check whether this node permits non-root NVIDIA hardware performance counters.
can_profile_metrics() {
    if [[ -r /proc/driver/nvidia/params ]]; then
        if grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params 2>/dev/null; then
            return 1
        fi
    fi
    return 0
}

# ----------------------------------------------------------------------
# Stage 1: Correctness build (-DCHECK) + all 6 Google Test suites
# ----------------------------------------------------------------------
echo "=== [Stage 1/4] Building with -DCHECK and validating all Google Test suites ==="
"${SCRIPT_DIR}/compile.sh" check
"${SCRIPT_DIR}/run_tests.sh"

if [[ "${ONLY_CHECK}" -eq 1 ]]; then
    echo "Validation complete (--only-check)."
    exit 0
fi

# ----------------------------------------------------------------------
# Stage 2: Clean Release build + system info + ptxas resource report
# ----------------------------------------------------------------------
echo ""
echo "=== [Stage 2/4] Building Release (no -DCHECK) and collecting ptxas resource report ==="
"${SCRIPT_DIR}/compile.sh" release

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${ROOT_DIR}/results/bench_all_${TIMESTAMP}"
mkdir -p "${OUT_DIR}/kernels" "${OUT_DIR}/pipeline"

# Record GPU, CUDA, and driver profiling permission status.
{
    echo "Date: $(date -Iseconds)"
    echo "Host: $(hostname)"
    echo "Git HEAD: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "Metrics mode requested: ${METRICS_MODE}"
    if command -v nvidia-smi >/dev/null 2>&1; then
        echo ""
        echo "--- nvidia-smi ---"
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
    fi
    if command -v nvcc >/dev/null 2>&1; then
        echo ""
        echo "--- nvcc --version ---"
        nvcc --version || true
    fi
    if [[ -r /proc/driver/nvidia/params ]]; then
        echo ""
        echo "--- RmProfilingAdminOnly ---"
        grep RmProfilingAdminOnly /proc/driver/nvidia/params || true
    fi
} > "${OUT_DIR}/system_info.txt"

# Guard against ERR_NVGPUCTRPERM on restricted compute nodes.
if [[ "${METRICS_MODE}" != "none" ]] && ! can_profile_metrics; then
    echo "WARNING: RmProfilingAdminOnly=1 on $(hostname) — hardware --metrics are blocked (ERR_NVGPUCTRPERM)." >&2
    echo "         Switch to the profiling node (e.g. bulbasaur-2) for --metrics." >&2
    echo "         Continuing with clean timings, ptxas, nvprof summary, and GPU trace (metrics disabled)." >&2
    METRICS_MODE="none"
fi

if [[ "${RUN_NVPROF}" -eq 1 ]] && ! command -v nvprof >/dev/null 2>&1; then
    echo "WARNING: nvprof not found in PATH — skipping nvprof profiling." >&2
    RUN_NVPROF=0
    METRICS_MODE="none"
fi

# Detect SM arch (e.g., 5.2 -> sm_52) for ptxas static register/spill report.
SM_ARCH="sm_52"
if [[ -r "${ROOT_DIR}/build-release/CMakeCache.txt" ]]; then
    cc="$(awk -F= '/^CMAKE_CUDA_ARCHITECTURES:/ { print $2; exit }' "${ROOT_DIR}/build-release/CMakeCache.txt" | cut -d';' -f1 | tr -d ' \r' || true)"
    [[ "${cc}" =~ ^[0-9]+$ ]] && SM_ARCH="sm_${cc}"
fi

if command -v nvcc >/dev/null 2>&1; then
    PTXAS_FILE="${OUT_DIR}/ptxas_resources.txt"
    echo "=== Static compiler resource report (nvcc --ptxas-options=-v -arch=${SM_ARCH}) ===" > "${PTXAS_FILE}"
    TMP_OBJ="$(mktemp --suffix=.o)"
    trap 'rm -f "${TMP_OBJ}"' EXIT
    for src in \
        src/project/gelu_forward.cu \
        src/project/residual_forward.cu \
        src/project/layernorm_forward.cu \
        src/project/softmax_forward.cu \
        src/project/attention_forward.cu \
        src/assemble/block_forward/pipeline_kernels.cu
    do
        echo "" >> "${PTXAS_FILE}"
        echo "--- ${src} ---" >> "${PTXAS_FILE}"
        nvcc -O3 -arch="${SM_ARCH}" -Iinclude -Isrc/assemble/block_forward \
             --ptxas-options=-v -c "${src}" -o "${TMP_OBJ}" 2>&1 | tee -a "${PTXAS_FILE}" >/dev/null || true
    done
    echo "  Saved ptxas resource report to ${PTXAS_FILE}"
fi

BLOCK_REPORT="${OUT_DIR}/block_sizes_occupancy.txt"
echo "=== Effective Grid/Block/Regs/SMem chosen by NVIDIA Occupancy API (nvprof --print-gpu-trace) ===" > "${BLOCK_REPORT}"

# ----------------------------------------------------------------------
# Stage 3: Standalone Kernels — all versions of all 5 kernels
# ----------------------------------------------------------------------
if [[ "${RUN_KERNELS}" -eq 1 ]]; then
    echo ""
    echo "=== [Stage 3/4] Standalone Kernels (all 14 versions across 5 ops, ${RUNS} runs each) ==="
    KERNELS_CSV="${OUT_DIR}/kernels_summary.csv"
    echo "kernel,version,gtest_filter,runs,avg_ms,min_ms,speedup_vs_v1,max_abs_diff,status" > "${KERNELS_CSV}"

    # Format: "op|version|exe|gtest_filter"
    KERNEL_CASES=(
        "gelu|V1|gelu_forward_test|Gelu.V1"
        "gelu|V2|gelu_forward_test|Gelu.V2"
        "residual|V1|residual_forward_test|ResidualForward.V1"
        "residual|V2|residual_forward_test|ResidualForward.V2"
        "layernorm|V1|layernorm_forward_test|LayernormForward.V1"
        "layernorm|V2|layernorm_forward_test|LayernormForward.V2"
        "layernorm|V3|layernorm_forward_test|LayernormForward.V3"
        "layernorm|V4|layernorm_forward_test|LayernormForward.V4"
        "softmax|V1|softmax_forward_test|SoftmaxForward.V1"
        "softmax|V2|softmax_forward_test|SoftmaxForward.V2"
        "softmax|V3|softmax_forward_test|SoftmaxForward.V3"
        "softmax|V4|softmax_forward_test|SoftmaxForward.V4"
        "attention|V1|attention_forward_test|AttentionForward.V1"
        "attention|V2|attention_forward_test|AttentionForward.V2"
    )

    K_SEP="+------------+---------+------------+------------+---------------+--------------+--------+"
    printf "\n%s\n" "${K_SEP}"
    printf "| %-10s | %-7s | %10s | %10s | %13s | %12s | %-6s |\n" \
           "Kernel" "Version" "Avg (ms)" "Min (ms)" "Speedup vs V1" "Max Diff" "Status"
    printf "%s\n" "${K_SEP}"

    declare -A K_BASE_MS=()
    for entry in "${KERNEL_CASES[@]}"; do
        IFS='|' read -r op ver exe filter <<< "${entry}"
        sum_ms="0"
        min_ms=""
        last_diff="n/a"

        for ((r = 1; r <= RUNS; r++)); do
            out="$("${ROOT_DIR}/bin/${exe}" --gtest_filter="${filter}")"
            ms="$(printf '%s\n' "${out}" | extract_ms)"
            last_diff="$(printf '%s\n' "${out}" | extract_max_diff)"
            sum_ms="$(awk -v a="${sum_ms}" -v b="${ms}" 'BEGIN { printf "%.6f", a + b }')"
            if [[ -z "${min_ms}" ]] || awk -v m="${ms}" -v cur="${min_ms}" 'BEGIN { exit !(m < cur) }'; then
                min_ms="${ms}"
            fi
        done

        avg_ms="$(awk -v s="${sum_ms}" -v n="${RUNS}" 'BEGIN { printf "%.4f", s / n }')"
        min_fmt="$(awk -v m="${min_ms}" 'BEGIN { printf "%.4f", m }')"
        if [[ "${ver}" == "V1" ]]; then
            K_BASE_MS["${op}"]="${avg_ms}"
        fi
        sp_v1="$(awk -v b="${K_BASE_MS[${op}]}" -v g="${avg_ms}" 'BEGIN { printf "%.2f", (g > 0 ? b / g : 0) }')"

        printf "| %-10s | %-7s | %10s | %10s | %12sx | %12s |  %-5s |\n" \
               "${op}" "${ver}" "${avg_ms}" "${min_fmt}" "${sp_v1}" "${last_diff:-n/a}" "PASS"
        echo "${op},${ver},${filter},${RUNS},${avg_ms},${min_fmt},${sp_v1},${last_diff:-n/a},PASS" >> "${KERNELS_CSV}"

        if [[ "${RUN_NVPROF}" -eq 1 ]]; then
            tag="${op}_${ver}"
            nvprof --log-file "${OUT_DIR}/kernels/nvprof_${tag}.txt" \
                   "${ROOT_DIR}/bin/${exe}" --gtest_filter="${filter}" >/dev/null
            nvprof --print-gpu-trace --log-file "${OUT_DIR}/kernels/nvprof_trace_${tag}.txt" \
                   "${ROOT_DIR}/bin/${exe}" --gtest_filter="${filter}" >/dev/null
            # Record first kernel launch line (Grid, Block, Regs, SSMem, DSMem) into block_sizes_occupancy.txt.
            {
                echo ""
                echo "[${op} ${ver}]"
                grep -m 1 -E "_kernel|forward_kernel" "${OUT_DIR}/kernels/nvprof_trace_${tag}.txt" || true
            } >> "${BLOCK_REPORT}"

            if [[ "${METRICS_MODE}" != "none" ]]; then
                nvprof --metrics "${NVPROF_METRICS}" \
                       --log-file "${OUT_DIR}/kernels/nvprof_metrics_${tag}.txt" \
                       "${ROOT_DIR}/bin/${exe}" --gtest_filter="${filter}" >/dev/null \
                    || echo "  [WARN] nvprof --metrics returned non-zero for ${tag}" >&2
            fi
            if [[ "${RUN_NVVP}" -eq 1 ]]; then
                nvprof -o "${OUT_DIR}/kernels/timeline_${tag}.nvvp" \
                       "${ROOT_DIR}/bin/${exe}" --gtest_filter="${filter}" >/dev/null \
                    || echo "  [WARN] nvprof -o returned non-zero for ${tag}" >&2
            fi
        fi
    done
    printf "%s\n" "${K_SEP}"
fi

# ----------------------------------------------------------------------
# Stage 4: Full Cartesian Pipeline Matrix (32 kernel configs x 8 pipelines V0..V7 = 256 cases)
# ----------------------------------------------------------------------
if [[ "${RUN_PIPELINE}" -eq 1 ]]; then
    echo ""
    echo "=== [Stage 4/4] Full Cartesian Pipeline Matrix (32 kernel configs x 8 pipelines V0..V7 = 256 cases, ${RUNS} runs each) ==="
    PIPE_CSV="${OUT_DIR}/pipeline_summary.csv"
    echo "config,pipeline,name,ln,gelu,res,attn,runs,avg_ms,min_ms,speedup_vs_cpu,speedup_vs_v0_base,speedup_vs_same_pv_base,max_abs_diff,status" > "${PIPE_CSV}"

    echo "=== Measuring CPU reference baseline ==="
    cpu_out="$("${ROOT_DIR}/bin/block_forward" 1 cpu)"
    cpu_ms="$(printf '%s\n' "${cpu_out}" | extract_ms)"
    echo "  CPU: ${cpu_ms} ms/forward pass"
    echo "cpu_ref,cpu,cpu_ref,0,0,0,0,1,${cpu_ms},${cpu_ms},1.00,-,-,0,PASS" >> "${PIPE_CSV}"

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

    # Full Cartesian product: 4 LN x 2 GELU x 2 RES x 2 ATTN = 32 kernel configs.
    # First entry is always ln1_gelu1_res1_attn1 so baseline speedups are seeded first.
    PIPELINE_CONFIGS=()
    for attn_v in 1 2; do
        for ln_v in 1 2 3 4; do
            for gelu_v in 1 2; do
                for res_v in 1 2; do
                    cfg_tag="ln${ln_v}_gelu${gelu_v}_res${res_v}_attn${attn_v}"
                    cfg_desc="LN=${ln_v}, GELU=${gelu_v}, RES=${res_v}, ATTN=${attn_v}"
                    PIPELINE_CONFIGS+=("${cfg_tag}|${ln_v}|${gelu_v}|${res_v}|${attn_v}|${cfg_desc}")
                done
            done
        done
    done

    P_SEP="+----------------------+------------+------------+----------------+----------------+---------------+--------------+--------+"
    declare -A BASE_PV_MS=()
    V0_BASE_MS=""

    for cfg_entry in "${PIPELINE_CONFIGS[@]}"; do
        IFS='|' read -r cfg_tag ln_v gelu_v res_v attn_v cfg_desc <<< "${cfg_entry}"
        cfg_dir="${OUT_DIR}/pipeline/${cfg_tag}"

        # Run nvprof summary/trace on the 9 representative configs (baseline, single-op ablations, best)
        # or on all 32 configs when --all-metrics is explicitly requested.
        is_profile_cfg=0
        case "${cfg_tag}" in
            ln1_gelu1_res1_attn1|ln2_gelu1_res1_attn1|ln3_gelu1_res1_attn1|ln4_gelu1_res1_attn1|\
            ln1_gelu2_res1_attn1|ln1_gelu1_res2_attn1|ln1_gelu1_res1_attn2|\
            ln3_gelu2_res2_attn2|ln4_gelu2_res2_attn2)
                is_profile_cfg=1
                ;;
        esac
        if [[ "${METRICS_MODE}" == "all" ]]; then
            is_profile_cfg=1
        fi
        if [[ "${RUN_NVPROF}" -eq 1 && "${is_profile_cfg}" -eq 1 ]]; then
            mkdir -p "${cfg_dir}"
        fi

        echo ""
        echo "=== Config [${cfg_tag}]: ${cfg_desc} ==="
        printf "%s\n" "${P_SEP}"
        printf "| %-20s | %10s | %10s | %14s | %14s | %13s | %12s | %-6s |\n" \
               "Pipeline" "Avg (ms)" "Min (ms)" "Speedup vs CPU" "vs V0 all_v1" "vs same PV v1" "Max Diff" "Status"
        printf "%s\n" "${P_SEP}"

        for idx in "${!PIPELINES[@]}"; do
            pv="${PIPELINES[$idx]}"
            name="${PIPELINE_NAMES[$idx]}"
            short_name="${name#v*-}"
            label="V${pv}  ${short_name}"
            cmd_args=(1 gpu "${pv}" "${attn_v}" --ln "${ln_v}" --gelu "${gelu_v}" --res "${res_v}")

            sum_ms="0"
            min_ms=""
            last_diff="n/a"
            for ((r = 1; r <= RUNS; r++)); do
                out="$("${ROOT_DIR}/bin/block_forward" "${cmd_args[@]}")"
                ms="$(printf '%s\n' "${out}" | extract_ms)"
                last_diff="$(printf '%s\n' "${out}" | extract_max_diff)"
                sum_ms="$(awk -v a="${sum_ms}" -v b="${ms}" 'BEGIN { printf "%.6f", a + b }')"
                if [[ -z "${min_ms}" ]] || awk -v m="${ms}" -v cur="${min_ms}" 'BEGIN { exit !(m < cur) }'; then
                    min_ms="${ms}"
                fi
            done

            avg_ms="$(awk -v s="${sum_ms}" -v n="${RUNS}" 'BEGIN { printf "%.4f", s / n }')"
            min_fmt="$(awk -v m="${min_ms}" 'BEGIN { printf "%.4f", m }')"

            if [[ "${cfg_tag}" == "ln1_gelu1_res1_attn1" ]]; then
                BASE_PV_MS["${pv}"]="${avg_ms}"
                if [[ "${pv}" -eq 0 ]]; then
                    V0_BASE_MS="${avg_ms}"
                fi
            fi

            sp_cpu="$(awk -v c="${cpu_ms}" -v g="${avg_ms}" 'BEGIN { printf "%.2f", (g > 0 ? c / g : 0) }')"
            sp_v0="$(awk -v b="${V0_BASE_MS}" -v g="${avg_ms}" 'BEGIN { printf "%.2f", (g > 0 ? b / g : 0) }')"
            sp_pv="$(awk -v b="${BASE_PV_MS[${pv}]}" -v g="${avg_ms}" 'BEGIN { printf "%.2f", (g > 0 ? b / g : 0) }')"

            printf "| %-20s | %10s | %10s | %13sx | %13sx | %12sx | %12s |  %-5s |\n" \
                   "${label}" "${avg_ms}" "${min_fmt}" "${sp_cpu}" "${sp_v0}" "${sp_pv}" "${last_diff:-n/a}" "PASS"
            echo "${cfg_tag},v${pv},${name},${ln_v},${gelu_v},${res_v},${attn_v},${RUNS},${avg_ms},${min_fmt},${sp_cpu},${sp_v0},${sp_pv},${last_diff:-n/a},PASS" >> "${PIPE_CSV}"

            if [[ "${RUN_NVPROF}" -eq 1 && "${is_profile_cfg}" -eq 1 ]]; then
                nvprof --log-file "${cfg_dir}/nvprof_${name}.txt" \
                       "${ROOT_DIR}/bin/block_forward" "${cmd_args[@]}" >/dev/null
                nvprof --print-gpu-trace --log-file "${cfg_dir}/nvprof_trace_${name}.txt" \
                       "${ROOT_DIR}/bin/block_forward" "${cmd_args[@]}" >/dev/null

                # Record fused_residual_layernorm and strided_qkv occupancy block sizes once.
                if [[ "${cfg_tag}" == "ln1_gelu1_res1_attn1" && "${pv}" -eq 5 ]]; then
                    {
                        echo ""
                        echo "[pipeline v5 ln1_gelu1_res1_attn1 — fused_residual_layernorm & strided_qkv_naive]"
                        grep -m 1 "fused_residual_layernorm_kernel" "${cfg_dir}/nvprof_trace_${name}.txt" || true
                        grep -m 1 "attention_strided_qkv_naive_kernel" "${cfg_dir}/nvprof_trace_${name}.txt" || true
                    } >> "${BLOCK_REPORT}"
                fi

                # Decide whether to collect expensive hardware metrics for this (config, pipeline).
                do_pipe_metrics=0
                if [[ "${METRICS_MODE}" == "all" ]]; then
                    do_pipe_metrics=1
                elif [[ "${METRICS_MODE}" == "key" ]]; then
                    if [[ ("${cfg_tag}" == "ln1_gelu1_res1_attn1" || "${cfg_tag}" == "ln1_gelu1_res1_attn2" || "${cfg_tag}" == "ln3_gelu2_res2_attn2") \
                          && ("${pv}" -eq 0 || "${pv}" -eq 5 || "${pv}" -eq 6 || "${pv}" -eq 7) ]]; then
                        do_pipe_metrics=1
                    fi
                fi

                if [[ "${do_pipe_metrics}" -eq 1 ]]; then
                    nvprof --metrics "${NVPROF_METRICS}" \
                           --log-file "${cfg_dir}/nvprof_metrics_${name}.txt" \
                           "${ROOT_DIR}/bin/block_forward" "${cmd_args[@]}" >/dev/null \
                        || echo "  [WARN] nvprof --metrics returned non-zero for ${cfg_tag}/${name}" >&2
                fi
                if [[ "${RUN_NVVP}" -eq 1 ]]; then
                    nvprof -o "${cfg_dir}/timeline_${name}.nvvp" \
                           "${ROOT_DIR}/bin/block_forward" "${cmd_args[@]}" >/dev/null \
                        || echo "  [WARN] nvprof -o returned non-zero for ${cfg_tag}/${name}" >&2
                fi
            fi
        done
        printf "%s\n" "${P_SEP}"
    done
fi

echo ""
echo "============================================================"
echo "=== bench_all complete ==="
echo "  Output directory : ${OUT_DIR}"
echo "  System info      : ${OUT_DIR}/system_info.txt"
echo "  ptxas resources  : ${OUT_DIR}/ptxas_resources.txt"
echo "  Occupancy blocks : ${OUT_DIR}/block_sizes_occupancy.txt"
[[ "${RUN_KERNELS}" -eq 1 ]] && echo "  Kernels CSV      : ${OUT_DIR}/kernels_summary.csv"
[[ "${RUN_PIPELINE}" -eq 1 ]] && echo "  Pipeline CSV     : ${OUT_DIR}/pipeline_summary.csv"
echo "============================================================"
