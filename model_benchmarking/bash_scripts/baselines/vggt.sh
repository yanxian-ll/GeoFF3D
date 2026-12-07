#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_NAME=vggt
MODEL_OVERRIDES=(
  "+model/task=images_only"
  "model.model_config.pretrained_model_name_or_path=${VGGT_BASE_MODEL:-$REPO_ROOT/checkpoints/vggt}"
)
source "$SCRIPT_DIR/_dense_n_view_model.sh" "$@"
