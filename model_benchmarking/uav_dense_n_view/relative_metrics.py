"""Scale-independent relative geometry and pose metrics."""

from __future__ import annotations

import numpy as np
import torch


def _sequence_scale(
    values: list[torch.Tensor], masks: list[torch.Tensor]
) -> torch.Tensor:
    norms = []
    for value, mask in zip(values, masks):
        valid = mask & torch.isfinite(value).all(-1)
        if valid.any():
            norms.append(torch.linalg.vector_norm(value[valid], dim=-1))
    if not norms:
        return torch.tensor(float("nan"), device=values[0].device)
    return torch.cat(norms).double().mean().clamp_min(1e-12)


def compute_relative_point_metrics(
    gt_points: list[torch.Tensor],
    pred_points: list[torch.Tensor],
    valid_masks: list[torch.Tensor],
) -> dict[str, float]:
    """Compare pointmaps after independent sequence-scale normalization."""
    gt_scale = _sequence_scale(gt_points, valid_masks)
    pred_scale = _sequence_scale(pred_points, valid_masks)
    errors, deltas = [], []
    for gt, pred, mask in zip(gt_points, pred_points, valid_masks):
        valid = mask & torch.isfinite(gt).all(-1) & torch.isfinite(pred).all(-1)
        if not valid.any():
            continue
        gt_norm = gt[valid].double() / gt_scale
        pred_norm = pred[valid].double() / pred_scale
        errors.append(torch.linalg.vector_norm(pred_norm - gt_norm, dim=-1))
        gt_radius = torch.linalg.vector_norm(gt_norm, dim=-1).clamp_min(1e-12)
        pred_radius = torch.linalg.vector_norm(pred_norm, dim=-1).clamp_min(1e-12)
        ratio = torch.maximum(gt_radius / pred_radius, pred_radius / gt_radius)
        deltas.append((ratio < 1.03).double())
    if not errors:
        return {"relative_pointmap_mae": float("nan")}
    error = torch.cat(errors)
    return {
        "relative_pointmap_mae": float(error.mean().item()),
        "relative_pointmap_rmse": float(torch.sqrt((error**2).mean()).item()),
        "relative_pointmap_delta_1p03": float(torch.cat(deltas).mean().item()),
    }


def compute_relative_depth_metrics(
    gt_depths: list[torch.Tensor],
    pred_depths: list[torch.Tensor],
    gt_points: list[torch.Tensor],
    pred_points: list[torch.Tensor],
    valid_masks: list[torch.Tensor],
) -> dict[str, float]:
    """Compare depths after the pointmaps' independent sequence normalization."""
    gt_scale = _sequence_scale(gt_points, valid_masks)
    pred_scale = _sequence_scale(pred_points, valid_masks)
    errors, deltas = [], []
    for gt, pred, mask in zip(gt_depths, pred_depths, valid_masks):
        valid = (
            mask
            & torch.isfinite(gt)
            & torch.isfinite(pred)
            & (gt > 0)
            & (pred > 0)
        )
        if not valid.any():
            continue
        gt_norm = gt[valid].double() / gt_scale
        pred_norm = pred[valid].double() / pred_scale
        errors.append((pred_norm - gt_norm).abs())
        ratio = torch.maximum(gt_norm / pred_norm, pred_norm / gt_norm)
        deltas.append((ratio < 1.03).double())
    if not errors:
        return {
            "relative_depth_mae": float("nan"),
            "relative_depth_rmse": float("nan"),
            "relative_depth_delta_1p03": float("nan"),
        }
    error = torch.cat(errors)
    return {
        "relative_depth_mae": float(error.mean().item()),
        "relative_depth_rmse": float(torch.sqrt((error**2).mean()).item()),
        "relative_depth_delta_1p03": float(torch.cat(deltas).mean().item()),
    }


def _rotation_error_deg(gt_rotation: torch.Tensor, pred_rotation: torch.Tensor):
    relative = gt_rotation.transpose(-1, -2) @ pred_rotation
    cosine = ((torch.diagonal(relative, dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cosine))


def _translation_angle_deg(gt: torch.Tensor, pred: torch.Tensor):
    valid = (torch.linalg.vector_norm(gt, dim=-1) > 1e-12) & (
        torch.linalg.vector_norm(pred, dim=-1) > 1e-12
    )
    if not valid.any():
        return torch.empty(0, device=gt.device, dtype=gt.dtype), valid
    cosine = torch.nn.functional.cosine_similarity(gt[valid], pred[valid], dim=-1)
    return torch.rad2deg(torch.acos(cosine.clamp(-1, 1))), valid


def compute_relative_pose_metrics(
    gt_poses: torch.Tensor,
    pred_poses: torch.Tensor,
    *,
    auc_threshold_deg: float = 5.0,
) -> dict[str, float]:
    """All-pairs relative rotation and translation-direction metrics."""
    gt_poses = torch.as_tensor(gt_poses, dtype=torch.float64)
    pred_poses = torch.as_tensor(pred_poses, dtype=torch.float64)
    if gt_poses.shape[0] < 2:
        return {"relative_pose_rotation_rmse_deg": float("nan")}
    pairs = torch.combinations(torch.arange(gt_poses.shape[0]), r=2)
    gt_relative = torch.linalg.inv(gt_poses[pairs[:, 0]]) @ gt_poses[pairs[:, 1]]
    pred_relative = torch.linalg.inv(pred_poses[pairs[:, 0]]) @ pred_poses[pairs[:, 1]]
    rotation = _rotation_error_deg(gt_relative[:, :3, :3], pred_relative[:, :3, :3])
    translation, translation_valid = _translation_angle_deg(
        gt_relative[:, :3, 3], pred_relative[:, :3, 3]
    )
    if translation.numel() == 0:
        translation_rmse = float("nan")
        auc = float("nan")
    else:
        translation_rmse = float(torch.sqrt((translation**2).mean()).item())
        pair_error = torch.maximum(rotation[translation_valid], translation)
        thresholds = torch.linspace(
            0, auc_threshold_deg, 101, device=pair_error.device, dtype=pair_error.dtype
        )
        recall = (pair_error[:, None] <= thresholds[None]).double().mean(0)
        auc = float(np.trapezoid(recall.cpu().numpy(), thresholds.cpu().numpy()))
        auc = auc / float(auc_threshold_deg) * 100.0
    return {
        "relative_pose_rotation_rmse_deg": float(
            torch.sqrt((rotation**2).mean()).item()
        ),
        "relative_pose_translation_angle_rmse_deg": translation_rmse,
        f"relative_pose_auc_{float(auc_threshold_deg):g}deg": auc,
    }
