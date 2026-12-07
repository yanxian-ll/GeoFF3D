#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

command=(
  python3 "$REPO_ROOT/model_benchmarking/summarize_model_baselines.py"
  --results-root "${RESULTS_ROOT:-${EXPERIMENTS_ROOT:-$REPO_ROOT/experiments}/model_benchmarking}"
  --views ${VIEWS:-8 16 24 32}
)
if [[ -n "${ALIGNMENT_METHOD:-}" ]]; then
  command+=(--alignment-method "$ALIGNMENT_METHOD")
fi
command+=("$@")
"${command[@]}"
