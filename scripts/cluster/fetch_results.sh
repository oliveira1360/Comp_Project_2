#!/usr/bin/env bash
# Download benchmark CSVs, nvprof logs, and .nvvp timelines from a remote cluster
# host into the local results/ directory (already ignored by .gitignore).
#
# Usage:
#   ./scripts/cluster/fetch_results.sh [ssh_host] [remote_results_dir] [-h|--help]
#
# Examples:
#   ./scripts/cluster/fetch_results.sh                                          # from cluster-compute
#   ./scripts/cluster/fetch_results.sh cluster-profile /tmp/tmp.tPWc2T0fHG/Comp_Project_2/results

set -euo pipefail

# Always resolve local destination relative to repository root.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOCAL_DIR="${ROOT_DIR}/results"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

SSH_HOST="${1:-cluster-profile}"
REMOTE_DIR="${2:-/tmp/tmp.tPWc2T0fHG/Comp_Project_2/results}"

mkdir -p "${LOCAL_DIR}"

echo "=== Fetching results from ${SSH_HOST}:${REMOTE_DIR}/ -> ${LOCAL_DIR}/ ==="
rsync -avz --progress "${SSH_HOST}:${REMOTE_DIR}/" "${LOCAL_DIR}/"

echo ""
echo "=== Local results directories ==="
ls -lt "${LOCAL_DIR}"
