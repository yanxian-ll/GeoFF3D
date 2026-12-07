"""Evaluation protocol orchestration for one sampled multi-view set."""

from __future__ import annotations

import torch

from .alignment import (
    estimate_alignment,
    transform_points,
    transform_poses,
)
from .depth_metrics import compute_depth_metrics
from .point_metrics import compute_point_metrics
from .pose_metrics import compute_pose_metrics
from .ray_metrics import compute_ray_metrics
from .relative_metrics import (
    compute_relative_depth_metrics,
    compute_relative_point_metrics,
    compute_relative_pose_metrics,
)
from .scale_metrics import compute_scale_metrics
from .types import SampleData


def _point_correspondences(sample: SampleData, limit: int):
    gt_values, pred_values = [], []
    for gt, pred, mask in zip(sample.gt_points, sample.pred_points, sample.valid_masks):
        valid = mask & torch.isfinite(gt).all(-1) & torch.isfinite(pred).all(-1)
        gt_values.append(gt[valid])
        pred_values.append(pred[valid])
    gt = torch.cat(gt_values)
    pred = torch.cat(pred_values)
    if gt.shape[0] > limit:
        index = torch.linspace(0, gt.shape[0] - 1, limit, device=gt.device).long()
        gt, pred = gt[index], pred[index]
    return pred, gt


@torch.no_grad()
def evaluate_sample(
    sample: SampleData,
    *,
    alignment_method: str,
    alignment_max_correspondences: int,
    alignment_trim_quantile: float,
    fscore_thresholds_m: tuple[float, ...],
    max_fused_points: int,
    seed: int,
) -> dict[str, float]:
    # Pose alignment is estimated only from corresponding camera centers.
    pose_alignment = estimate_alignment(
        sample.pred_poses[:, :3, 3],
        sample.gt_poses[:, :3, 3],
        alignment_method,
        seed=seed,
        trim_quantile=alignment_trim_quantile,
    )
    pred_pose_aligned = transform_poses(sample.pred_poses, pose_alignment)

    # Points alignment is independently estimated from dense pixel correspondences.
    pred_corr, gt_corr = _point_correspondences(sample, alignment_max_correspondences)
    points_alignment = estimate_alignment(
        pred_corr,
        gt_corr,
        alignment_method,
        seed=seed,
        trim_quantile=alignment_trim_quantile,
    )
    pred_points_aligned = [
        transform_points(points, points_alignment) for points in sample.pred_points
    ]

    # Pose-S uses exactly the transform estimated by Points. No extra pose alignment.
    pred_pose_points_aligned = transform_poses(sample.pred_poses, points_alignment)

    metrics = {}
    metrics.update(compute_pose_metrics(sample.gt_poses, pred_pose_aligned))
    metrics.update(
        compute_pose_metrics(
            sample.gt_poses,
            pred_pose_points_aligned,
            suffix="_s",
        )
    )
    metrics.update(
        compute_point_metrics(
            sample.gt_points,
            pred_points_aligned,
            sample.valid_masks,
            fscore_thresholds_m=fscore_thresholds_m,
            max_fused_points=max_fused_points,
        )
    )
    metrics.update(
        compute_depth_metrics(
            sample.gt_depths,
            sample.pred_depths,
            sample.valid_masks,
            pred_to_gt_scale=points_alignment.scale,
        )
    )
    metrics.update(compute_scale_metrics(sample.gt_poses, sample.pred_poses))
    metrics.update(
        compute_ray_metrics(
            sample.gt_ray_directions,
            sample.pred_ray_directions,
            sample.valid_masks,
        )
    )
    metrics.update(
        compute_relative_point_metrics(
            sample.gt_points, sample.pred_points, sample.valid_masks
        )
    )
    metrics.update(
        compute_relative_depth_metrics(
            sample.gt_depths,
            sample.pred_depths,
            sample.gt_points,
            sample.pred_points,
            sample.valid_masks,
        )
    )
    metrics.update(compute_relative_pose_metrics(sample.gt_poses, sample.pred_poses))
    return metrics
