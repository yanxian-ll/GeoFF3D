#!/usr/bin/env bash
# Shared dense N-view benchmark runner. Source this file after setting MODEL_NAME.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CUDA_DEVICE="${1:-0}"
OVERWRITE=false
[[ "${2:-}" == "--overwrite" ]] && OVERWRITE=true

: "${MODEL_NAME:?MODEL_NAME must be set before sourcing this script}"

DATASET="${BENCHMARK_DATASET:-benchmark_518_uav}"
ALIGNMENT_METHOD="${ALIGNMENT_METHOD:-sim3}"
export HYDRA_FULL_ERROR=1 NUMEXPR_MAX_THREADS=16

# Entries are: batch_size num_views seed. Override SETTINGS for memory tuning or
# a subset run, for example: SETTINGS="1 32 32" bash .../pi3.sh 0.

IFS=';' read -r -a settings <<< "${SETTINGS:-4 8 8;3 16 16;2 24 24;1 32 32}"

for setting in "${settings[@]}"; do
  read -r batch_size num_views seed <<< "$setting"
  command=(
    python3 "$REPO_ROOT/model_benchmarking/uav_dense_n_view/benchmark.py"
    machine=aws
    seed="$seed"
    cuda_device="$CUDA_DEVICE"
    dataset="$DATASET"
    dataset.num_workers="${NUM_WORKERS:-12}"
    dataset.num_views="$num_views"
    batch_size="$batch_size"
    overwrite="$OVERWRITE"
    model="$MODEL_NAME"
    alignment_method="$ALIGNMENT_METHOD"
    "hydra.run.dir=${EXPERIMENTS_ROOT:-$REPO_ROOT/experiments}/model_benchmarking/dense_${num_views}_view/${RESULT_NAME:-$MODEL_NAME}/${ALIGNMENT_METHOD}"
  )
  command+=("${MODEL_OVERRIDES[@]}")
  "${command[@]}"
done
