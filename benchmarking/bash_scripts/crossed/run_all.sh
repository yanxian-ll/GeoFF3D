#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
PI3X_PRIOR_MODE="${PI3X_PRIOR_MODE:-enabled}"
RESULTS_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/experiments/benchmarking/crossed_metric_depth_${PI3X_PRIOR_MODE}}"
failed=0
dry_run=false
for argument in "$@"; do
  if [[ "$argument" == "--dry-run" ]]; then dry_run=true; fi
done
for arm in A_pi3x_sim3 B_pi3x_ga C_geoff3d_sim3 D_geoff3d_ga; do
  case "$arm" in
    A_*) model=pi3x; align=sim3; post=sim3 ;;
    B_*) model=pi3x; align=orientation_scale_yaw_translation; post=yaw_translation ;;
    C_*) model=geoff3d; align=sim3; post=sim3 ;;
    D_*) model=geoff3d; align=scale_yaw_translation; post=yaw_translation ;;
  esac
  if python3 "$ROOT_DIR/benchmarking/bash_scripts/ours/run_all.py" \
    --methods "$model" --scene-list "$SCRIPT_DIR/scenes.yaml" \
    --output-root "$RESULTS_ROOT" \
    --output-name "$arm" "$@" \
    align="$align" post_chunk_align_mode="$post" \
    footprint_estimation=prior spatial_partition=footprint_tree \
    max_chunk_size=30 min_chunk_size=8 depth_prior=pred ray_prior=pred \
    pi3x_prior_mode="$PI3X_PRIOR_MODE" \
    pose_prior=input rotation_prior=input translation_prior=input \
    pose_perturb=true pose_perturb_seed_offset=930001 inference_seed=0 \
    post_chunk_align=true max_image_size=518 depth_conf_filter=true conf_quantile=0.25; then
    :
  else
    failed=1
    echo "[WARN] $arm has failed scenes; continuing with remaining arms."
  fi
  if [[ "$dry_run" == false ]]; then
    python3 "$SCRIPT_DIR/summarize.py" --results-root "$RESULTS_ROOT"
  fi
done

exit "$failed"
