#!/usr/bin/env python3
"""Benchmark sampled dense N-view model capability on UAV datasets."""

from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.backends import cudnn
from tqdm import tqdm

from geoff3d.datasets import get_test_data_loader, get_test_many_ar_data_loader
from geoff3d.models import init_model
from geoff3d.utils.misc import StreamToLogger
from geoff3d.utils.torch_hub_setup import configure_torch_hub
from model_benchmarking.uav_dense_n_view.alignment import (
    normalize_alignment_method,
)
from model_benchmarking.uav_dense_n_view.data import collect_samples
from model_benchmarking.uav_dense_n_view.evaluator import evaluate_sample

LOG = logging.getLogger(__name__)

REQUIRED_RESULT_METRICS = {
    "ate_mean_m",
    "ate_rmse_m",
    "rotation_mae_deg",
    "ate_mean_m_s",
    "ate_rmse_m_s",
    "rotation_mae_deg_s",
    "pointmap_mae_m",
    "pointmap_rmse_m",
    "chamfer_l1_m",
    "depth_mae_m",
    "depth_rmse_m",
    "relative_depth_mae",
    "relative_depth_rmse",
    "relative_depth_delta_1p03",
    "ray_angle_mean_deg",
    "ray_angle_rmse_deg",
    "relative_pointmap_rmse",
    "relative_pose_rotation_rmse_deg",
    "relative_pose_translation_angle_rmse_deg",
    "relative_pose_auc_5deg",
    "scale_relative_error",
    "scale_log_error",
}

# Stable JSON field order, grouped by metric family. Threshold-dependent dense
# metrics (precision/recall/F-score) are inserted at the ``dense_thresholds``
# marker; new metrics not listed here are retained at the end.
METRIC_ORDER = (
    # Pose
    "ate_mean_m",
    "ate_rmse_m",
    "rotation_mae_deg",
    "ate_mean_m_s",
    "ate_rmse_m_s",
    "rotation_mae_deg_s",
    "relative_pose_rotation_rmse_deg",
    "relative_pose_translation_angle_rmse_deg",
    "relative_pose_auc_5deg",
    # Points / pointmaps
    "pointmap_mae_m",
    "pointmap_rmse_m",
    "relative_pointmap_mae",
    "relative_pointmap_rmse",
    "relative_pointmap_delta_1p03",
    # Depth
    "depth_mae_m",
    "depth_rmse_m",
    "relative_depth_mae",
    "relative_depth_rmse",
    "relative_depth_delta_1p03",
    # Dense reconstruction and rays
    "accuracy_m",
    "completeness_m",
    "chamfer_l1_m",
    "dense_thresholds",
    "ray_angle_mean_deg",
    "ray_angle_rmse_deg",
    "ray_angle_median_deg",
    # Scale
    "scale_relative_error",
    "scale_log_error",
)


def _select(cfg, key, default=None):
    return OmegaConf.select(cfg, key, default=default)


def resolve_device(cfg) -> torch.device:
    requested = str(_select(cfg, "device", "auto")).lower()
    cuda_device = _select(cfg, "cuda_device", None)
    if cuda_device is not None:
        requested = f"cuda:{int(cuda_device)}"
    elif requested in {"auto", "cuda"}:
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA requested but unavailable: {device}")
        torch.cuda.set_device(device)
    print(f"[benchmark] device={device}")
    return device


def build_data_loader(dataset, batch_size: int, num_workers: int):
    use_multi_feature = (
        isinstance(getattr(dataset, "num_views", None), (list, tuple))
        or len(getattr(dataset, "_resolutions", [None])) > 1
    )
    loader_fn = (
        get_test_many_ar_data_loader if use_multi_feature else get_test_data_loader
    )
    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_mem": True,
        "drop_last": False,
    }
    if not use_multi_feature:
        kwargs["shuffle"] = False
    return loader_fn(dataset, **kwargs)


def _dataset_configs(cfg) -> dict[str, str]:
    entries = [item for item in cfg.dataset.test_dataset.split("+") if "(" in item]
    return {entry.split("(")[0].strip().split()[-1]: entry for entry in entries}


def _move_batch_to_device(batch, device):
    ignored = {
        "depthmap",
        "dataset",
        "label",
        "instance",
        "idx",
        "true_shape",
        "rng",
        "data_norm_type",
    }
    for view in batch:
        if "idx" in view:
            view["idx"] = view["idx"][2:]
        for key, value in list(view.items()):
            if key not in ignored and torch.is_tensor(value):
                view[key] = value.to(device, non_blocking=True)


def _order_metrics(record: dict[str, float]) -> dict[str, float]:
    obsolete_metrics = {
        "sample_valid",
        "scale_gt_trajectory_extent_m",
        "scale_pred_trajectory_extent_m",
        "scale_ratio",
    }
    record = {
        name: value
        for name, value in record.items()
        if name not in obsolete_metrics
        and not name.startswith(("pose_alignment_", "points_alignment_"))
    }
    ordered = {}
    for name in METRIC_ORDER:
        if name == "dense_thresholds":
            threshold_names = sorted(
                (
                    key
                    for key in record
                    if key.startswith(("precision_", "recall_", "fscore_"))
                ),
                key=lambda key: (
                    {"precision": 0, "recall": 1, "fscore": 2}[key.split("_", 1)[0]],
                    key.split("_", 1)[1],
                ),
            )
            for key in threshold_names:
                ordered[key] = record[key]
        elif name in record:
            ordered[name] = record[name]
    for name in sorted(set(record) - set(ordered)):
        ordered[name] = record[name]
    return ordered


def _mean_metrics(records: list[dict[str, float]]) -> dict[str, float]:
    names = sorted({name for record in records for name in record})
    return _order_metrics(
        {
            name: float(np.nanmean([record.get(name, np.nan) for record in records]))
            for name in names
        }
    )


def _read_json_dict(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _load_completed_dataset(
    output_dir: Path,
    dataset_name: str,
) -> dict[str, float] | None:
    average = _read_json_dict(output_dir / f"{dataset_name}_average.json")
    per_scene = _read_json_dict(output_dir / f"{dataset_name}_per_scene.json")
    if not average or not per_scene:
        return None
    if not REQUIRED_RESULT_METRICS.issubset(average):
        return None
    if any(
        not isinstance(metrics, dict)
        or not REQUIRED_RESULT_METRICS.issubset(metrics)
        for metrics in per_scene.values()
    ):
        return None
    return _order_metrics(average)


@torch.no_grad()
def run_benchmark(cfg: DictConfig) -> None:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg)
    seed = int(cfg.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = not bool(cfg.disable_cudnn_benchmark)

    alignment_method = normalize_alignment_method(cfg.alignment_method)
    protocol = {
        "version": 1,
        "alignment_method": alignment_method,
        "alignment_sources": {
            "pose": "camera_centers",
            "points": "dense_pixel_correspondences",
            "pose_s": "points_alignment_transform",
        },
        "no_metric_performs_internal_alignment": True,
        "depth_protocol": {
            "metric": "prediction_scaled_by_points_alignment_scale",
            "relative": "independent_sequence_avg_distance_normalization",
        },
        "relative_protocols": {
            "points": "independent_sequence_scale_normalization",
            "pose": "all_pairs_rotation_and_translation_direction",
            "rpe": "fixed_frame_offset_relative_motion_after_selected_alignment",
        },
        "scale_protocol": "raw_corresponding_camera_centers_without_gt_alignment",
        "ray_protocol": "camera_frame_unit_ray_angular_error_without_alignment",
        "fscore_thresholds_m": list(cfg.fscore_thresholds_m),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    amp_enabled = bool(cfg.amp) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg.amp_dtype) == "bf16" else torch.float16
    dataset_configs = _dataset_configs(cfg)
    all_dataset_results = {}
    pending_datasets = {}
    allow_skip = not bool(cfg.overwrite)
    for dataset_name, dataset_config in dataset_configs.items():
        completed = (
            _load_completed_dataset(output_dir, dataset_name) if allow_skip else None
        )
        if completed is None:
            pending_datasets[dataset_name] = dataset_config
        else:
            LOG.info("[benchmark] skip completed dataset: %s", dataset_name)
            all_dataset_results[dataset_name] = completed

    if pending_datasets:
        model = (
            init_model(
                cfg.model.model_str,
                cfg.model.model_config,
                torch_hub_force_reload=False,
            )
            .to(device)
            .eval()
        )
        if cfg.model.pretrained:
            checkpoint = torch.load(
                cfg.model.pretrained, map_location="cpu", weights_only=False
            )
            print(
                model.load_state_dict(
                    checkpoint.get("model", checkpoint), strict=False
                )
            )

    for dataset_name, dataset_config in pending_datasets.items():
        LOG.info("[benchmark] evaluate dataset: %s", dataset_name)
        loader = build_data_loader(
            dataset_config, int(cfg.batch_size), int(cfg.dataset.num_workers)
        )
        loader.dataset.set_epoch(0)
        per_scene = defaultdict(list)
        sample_index = 0
        for batch in tqdm(loader, desc=dataset_name):
            _move_batch_to_device(batch, device)
            with torch.autocast(device.type, enabled=amp_enabled, dtype=amp_dtype):
                predictions = model(batch)
            for sample in collect_samples(batch, predictions):
                metrics = evaluate_sample(
                    sample,
                    alignment_method=alignment_method,
                    alignment_max_correspondences=int(
                        cfg.alignment_max_correspondences
                    ),
                    alignment_trim_quantile=float(cfg.alignment_trim_quantile),
                    fscore_thresholds_m=tuple(
                        float(v) for v in cfg.fscore_thresholds_m
                    ),
                    max_fused_points=int(cfg.max_fused_points),
                    seed=seed + sample_index,
                )
                per_scene[sample.scene].append(metrics)
                sample_index += 1

        scene_results = {
            scene: _mean_metrics(records) for scene, records in per_scene.items()
        }
        dataset_records = [
            record for records in per_scene.values() for record in records
        ]
        dataset_average = _mean_metrics(dataset_records)
        (output_dir / f"{dataset_name}_per_scene.json").write_text(
            json.dumps(scene_results, indent=2), encoding="utf-8"
        )
        (output_dir / f"{dataset_name}_average.json").write_text(
            json.dumps(dataset_average, indent=2), encoding="utf-8"
        )
        all_dataset_results[dataset_name] = dataset_average

    ordered_results = {
        name: _order_metrics(all_dataset_results[name])
        for name in dataset_configs
        if name in all_dataset_results
    }
    ordered_results["average"] = _mean_metrics(list(ordered_results.values()))
    (output_dir / "results.json").write_text(
        json.dumps(ordered_results, indent=2), encoding="utf-8"
    )


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="dense_n_view_benchmark",
)
def main(cfg: DictConfig):
    cfg = OmegaConf.structured(OmegaConf.to_yaml(cfg))
    configure_torch_hub(cfg.machine)
    sys.stdout = StreamToLogger(LOG, logging.INFO)
    sys.stderr = StreamToLogger(LOG, logging.ERROR)
    run_benchmark(cfg)


if __name__ == "__main__":
    if "--overwrite" in sys.argv:
        sys.argv.remove("--overwrite")
        sys.argv.append("overwrite=true")
    main()
