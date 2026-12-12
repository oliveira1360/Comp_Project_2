#!/usr/bin/env bash
# Bash port of scripts/local/run_all.ps1: builds the project in Release mode
# and runs every *_test executable (every kernel version and pipeline version)
# on the local NVIDIA GPU, then prints a summary table (Avg/Min/Std/Speedup)
# and saves it as a CSV under results/.
#
# Usage:
#   ./scripts/local/run_all.sh [options]
#
# Options:
#   -r, --runs N          Number of runs per test executable (default: 3)
#   -s, --skip-build      Skip CMake configure/build and use existing bin/*_test
#   -f, --filter PATTERN  Only run test executables whose name contains PATTERN
#   -h, --help            Show this help message and exit
#
# Examples:
#   ./scripts/local/run_all.sh                     # build + run everything 3 times
#   ./scripts/local/run_all.sh --runs 7            # 7 runs per test (more stable averages)
#   ./scripts/local/run_all.sh --skip-build        # only run existing bin/*_test
#   ./scripts/local/run_all.sh --filter attention  # only attention_forward_test

set -euo pipefail
export LC_ALL=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

RUNS=3
SKIP_BUILD=0
FILTER=""

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -r|--runs)       RUNS="$2"; shift 2 ;;
        -s|--skip-build) SKIP_BUILD=1; shift ;;
        -f|--filter)     FILTER="$2"; shift 2 ;;
        -h|--help)       usage; exit 0 ;;
        *)
            echo "Unknown argument: '$1' (use -h for help)" >&2
            exit 1
            ;;
    esac
done

BIN_DIR="${ROOT_DIR}/bin"
BUILD_DIR="${ROOT_DIR}/build-release"

# ----------------------------------------------------------------------
# 1. Build (Release)
# ----------------------------------------------------------------------
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo "=== Building (Release -> ${BUILD_DIR}/) ==="
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "Error: nvcc not found in PATH." >&2
        exit 1
    fi
    if [[ ! -f "${ROOT_DIR}/third_party/googletest/CMakeLists.txt" ]]; then
        echo "Error: third_party/googletest not found. Run: git submodule update --init" >&2
        exit 1
    fi

    cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${BUILD_DIR}" --parallel
fi

# ----------------------------------------------------------------------
# 2. Discover *_test binaries matching optional filter
# ----------------------------------------------------------------------
EXES=()
for exe in "${BIN_DIR}"/*_test; do
    [[ -x "${exe}" ]] || continue
    base="$(basename "${exe}")"
    if [[ -z "${FILTER}" || "${base}" == *"${FILTER}"* ]]; then
        EXES+=("${exe}")
    fi
done

if [[ "${#EXES[@]}" -eq 0 ]]; then
    echo "Error: no executable *_test found in ${BIN_DIR} matching filter '${FILTER}'." >&2
    exit 1
fi

# ----------------------------------------------------------------------
# 3. Run every *_test RUNS times and collect per-test timings/status
# ----------------------------------------------------------------------
TMP_RAW="$(mktemp)"
trap 'rm -f "${TMP_RAW}"' EXIT

for exe in "${EXES[@]}"; do
    base="$(basename "${exe}")"
    for ((r = 1; r <= RUNS; r++)); do
        echo "=== ${base} (run ${r}/${RUNS}) ==="
        set +e
        out="$("${exe}" 2>&1)"
        rc=$?
        set -e
        printf '%s\n' "${out}" | awk -v exe="${base}" '
            /^\[ RUN[[:space:]]+\]/ {
                test = $3
                print "RUN\t" exe "\t" test
            }
            /(PASS|FAIL)[[:space:]]+\(max abs diff = / {
                status = ($0 ~ /FAIL[[:space:]]+\(max abs diff/) ? "FAIL" : "PASS"
                sub(/.*max abs diff = /, "")
                sub(/[[:space:]].*/, "")
                print "CHK\t" exe "\t" test "\t" status "\tmaxdiff " $0
            }
            /ms\/(launch|forward pass)/ {
                for (i = 1; i <= NF; i++) {
                    if ($(i + 1) ~ /^ms\/(launch|forward)/) {
                        print "TIM\t" exe "\t" test "\t" $i
                        break
                    }
                }
            }
            /^\[[[:space:]]+FAILED[[:space:]]+\]/ {
                if (NF >= 4) print "FLD\t" exe "\t" $3
            }
        ' >> "${TMP_RAW}"
        if [[ "${rc}" -ne 0 ]]; then
            echo "  exit code ${rc}" >&2
        fi
    done
done

# ----------------------------------------------------------------------
# 4. Aggregate stats (Avg, Min, Std, Speedup vs first version) + CSV
# ----------------------------------------------------------------------
RESULTS_DIR="${ROOT_DIR}/results"
mkdir -p "${RESULTS_DIR}"
CSV_FILE="${RESULTS_DIR}/bench_$(date +%Y%m%d_%H%M%S).csv"

echo ""
echo "=== Summary (${RUNS} run(s) per test; speedup vs. first timed version of each executable) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    gpu_info="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    [[ -n "${gpu_info}" ]] && echo "GPU: ${gpu_info}"
fi

awk -F'\t' -v csv="${CSV_FILE}" '
    BEGIN {
        n_keys = 0
        print "Executable,Test,Status,Runs,Avg (ms),Min (ms),Std (ms),Speedup,Check" > csv
    }
    $1 == "RUN" {
        k = $2 "|" $3
        if (!(k in seen)) {
            seen[k] = 1
            order[++n_keys] = k
            exe_of[k] = $2
            tst_of[k] = $3
            failed[k] = 0
            cnt[k] = 0
            chk[k] = ""
        }
    }
    $1 == "CHK" {
        k = $2 "|" $3
        if ($4 == "FAIL") failed[k] = 1
        chk[k] = $5
    }
    $1 == "TIM" {
        k = $2 "|" $3
        v = $4 + 0.0
        c = ++cnt[k]
        vals[k, c] = v
        sum[k] += v
        if (c == 1 || v < minv[k]) minv[k] = v
    }
    $1 == "FLD" {
        k = $2 "|" $3
        failed[k] = 1
    }
    END {
        sep = "+----------------------------------------+--------+------+----------+----------+----------+---------+----------------------+"
        print sep
        printf "| %-38s | %-6s | %4s | %8s | %8s | %8s | %7s | %-20s |\n", \
               "Test", "Status", "Runs", "Avg (ms)", "Min (ms)", "Std (ms)", "Speedup", "Check"
        print sep

        n_fail = 0
        for (i = 1; i <= n_keys; i++) {
            k = order[i]
            e = exe_of[k]
            t = tst_of[k]
            st = failed[k] ? "FAILED" : "OK"
            if (failed[k]) n_fail++

            c = cnt[k]
            avg_s = ""; min_s = ""; std_s = ""; sp_s = ""
            if (c > 0) {
                avg = sum[k] / c
                sq = 0.0
                for (j = 1; j <= c; j++) {
                    d = vals[k, j] - avg
                    sq += d * d
                }
                sd = sqrt(sq / c)
                avg_s = sprintf("%.4f", avg)
                min_s = sprintf("%.4f", minv[k])
                std_s = sprintf("%.4f", sd)
                if (!(e in base)) base[e] = avg
                if (avg > 0) sp_s = sprintf("%.2fx", base[e] / avg)
            }

            printf "| %-38s | %-6s | %4d | %8s | %8s | %8s | %7s | %-20s |\n", \
                   t, st, c, avg_s, min_s, std_s, sp_s, chk[k]
            printf "\"%s\",\"%s\",\"%s\",%d,%s,%s,%s,\"%s\",\"%s\"\n", \
                   e, t, st, c, avg_s, min_s, std_s, sp_s, chk[k] >> csv
        }
        print sep
        printf "\nSaved: %s\n", csv
        if (n_fail > 0) {
            printf "%d test(s) FAILED\n", n_fail > "/dev/stderr"
            exit 1
        }
        print "All tests passed."
    }
' "${TMP_RAW}"
