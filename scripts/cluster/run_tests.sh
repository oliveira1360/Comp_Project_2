#!/usr/bin/env bash
# Run all compiled Google Test suites in bin/ (kernel tests + block_forward_test)
# and print a consolidated PASS/FAIL summary.
#
# Usage:
#   ./scripts/cluster/run_tests.sh [filter] [gtest_flags...] [-h|--help]
#
# Examples:
#   ./scripts/cluster/run_tests.sh                            # run all 6 test suites
#   ./scripts/cluster/run_tests.sh block_forward              # run only block_forward_test
#   ./scripts/cluster/run_tests.sh attention --gtest_filter='*V2*'

set -euo pipefail

# Always run from repository root regardless of caller's working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

# Optional substring filter (only consumed if first arg is not a --gtest flag).
FILTER=""
if [[ $# -gt 0 ]]; then
    case "$1" in
        -h|--help)
            sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --*)
            # Treat leading flag as a GTest flag forwarded to all suites.
            ;;
        *)
            FILTER="$1"
            shift
            ;;
    esac
fi

ALL_SUITES=(
    gelu_forward_test
    residual_forward_test
    layernorm_forward_test
    softmax_forward_test
    attention_forward_test
    block_forward_test
)

# Select suites matching the optional substring filter.
SELECTED=()
for suite in "${ALL_SUITES[@]}"; do
    if [[ -z "${FILTER}" || "${suite}" == *"${FILTER}"* ]]; then
        SELECTED+=("${suite}")
    fi
done

if [[ "${#SELECTED[@]}" -eq 0 ]]; then
    echo "Error: no test suite matches filter '${FILTER}'." >&2
    exit 1
fi

# Verify every selected binary exists before executing.
for suite in "${SELECTED[@]}"; do
    if [[ ! -x "${ROOT_DIR}/bin/${suite}" ]]; then
        echo "Error: ${ROOT_DIR}/bin/${suite} not found or not executable." >&2
        echo "Compile first with: ./scripts/cluster/compile.sh check" >&2
        exit 1
    fi
done

PASSED=()
FAILED=()

# Execute each suite without aborting early so every failure appears in the summary.
for suite in "${SELECTED[@]}"; do
    echo ""
    echo "============================================================"
    echo "=== Running ${suite} ==="
    echo "============================================================"
    set +e
    if [[ $# -gt 0 ]]; then
        "${ROOT_DIR}/bin/${suite}" "$@"
    else
        "${ROOT_DIR}/bin/${suite}"
    fi
    rc=$?
    set -e

    if [[ "${rc}" -eq 0 ]]; then
        PASSED+=("${suite}")
    else
        FAILED+=("${suite}")
    fi
done

# Print final summary table.
echo ""
echo "============================================================"
echo "=== Test Summary ==="
echo "============================================================"
printf "| %-24s | %-6s |\n" "Test Suite" "Status"
printf "| :----------------------- | :----: |\n"
for suite in "${SELECTED[@]}"; do
    status="PASS"
    for f in "${FAILED[@]+"${FAILED[@]}"}"; do
        if [[ "${f}" == "${suite}" ]]; then
            status="FAIL"
            break
        fi
    done
    printf "| %-24s | %-6s |\n" "${suite}" "${status}"
done

if [[ "${#FAILED[@]}" -gt 0 ]]; then
    echo ""
    echo "${#FAILED[@]} test suite(s) FAILED." >&2
    exit 1
fi

echo ""
echo "All ${#PASSED[@]} test suite(s) PASSED."
