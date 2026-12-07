#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_NAME=geoff3d
ALIGNMENT_METHOD="${ALIGNMENT_METHOD:-sim3_yaw}"
MODEL_OVERRIDES=(
  "model/task=world_translation"
  "model.model_config.pretrained_model_name_or_path=${PI3X_BASE_MODEL:-$REPO_ROOT/checkpoints/pi3x}"
  "model.pretrained=${GEOFF3D_CHECKPOINT:-$REPO_ROOT/checkpoints/geoff3d/checkpoint-best.pth}"
)
source "$SCRIPT_DIR/_dense_n_view_model.sh" "$@"
