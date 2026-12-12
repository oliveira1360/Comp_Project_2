#!/usr/bin/env bash
# Configure and compile all CUDA kernel tests, block_forward_test, and block_forward.
#
# Usage:
#   ./scripts/cluster/compile.sh [check|release] [-h|--help]
#
# Modes:
#   check   (default) Release optimization (-O3) with -DCHECK enabled (build-check/).
#                     Activates CUDA_CHECK / PIPELINE_CUBLAS_CHECK for development & tests.
#   release           Clean Release build without -DCHECK (build-release/) for unbiased
#                     benchmark timings.

set -euo pipefail

# Always run from repository root regardless of caller's working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

MODE="${1:-check}"
case "${MODE}" in
    check)   BUILD_DIR="build-check" ;;
    release) BUILD_DIR="build-release" ;;
    -h|--help)
        sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
        exit 0
        ;;
    *)
        echo "Unknown build mode: '${MODE}' (expected 'check' or 'release')" >&2
        exit 1
        ;;
esac

# Verify Google Test is present before invoking CMake.
if [[ ! -f "${ROOT_DIR}/third_party/googletest/CMakeLists.txt" ]]; then
    echo "Error: third_party/googletest not found." >&2
    echo "Run once: git clone --depth 1 https://github.com/google/googletest.git third_party/googletest" >&2
    exit 1
fi

# Targets: all 5 kernel tests, the pipeline GTest suite, and the block_forward CLI.
# Note: block_forward has EXCLUDE_FROM_ALL in CMakeLists.txt, so it must be listed explicitly.
TARGETS=(
    gelu_forward_test
    residual_forward_test
    layernorm_forward_test
    softmax_forward_test
    attention_forward_test
    block_forward_test
    block_forward
)

echo "=== Configuring (${MODE} -> ${BUILD_DIR}/) ==="
if [[ "${MODE}" == "check" ]]; then
    cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CUDA_FLAGS="-DCHECK" -DCMAKE_CXX_FLAGS="-DCHECK"
else
    cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
fi

echo "=== Building ${#TARGETS[@]} targets in parallel ==="
cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}" --parallel

echo "=== Build complete (${MODE}). Binaries written to ${ROOT_DIR}/bin/ ==="
