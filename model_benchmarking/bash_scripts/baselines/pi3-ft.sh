#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_NAME=pi3
RESULT_NAME=pi3-ft
MODEL_OVERRIDES=(
  "+model/task=images_only"
  "model.model_config.pretrained_model_name_or_path=${PI3_BASE_MODEL:-$REPO_ROOT/checkpoints/pi3}"
  "model.pretrained=${PI3_FINETUNED_CHECKPOINT:-$REPO_ROOT/experiments/uav_training/pi3_finetuning_8v_4d_8ipg_2g/checkpoint-best.pth}"
)
source "$SCRIPT_DIR/_dense_n_view_model.sh" "$@"
