"""Corresponding pointmap and fused point-cloud metrics."""

from __future__ import annotations

import torch


def _nearest_distances(src: torch.Tensor, dst: torch.Tensor, chunk: int = 2048):
    distances = []
    for start in range(0, src.shape[0], chunk):
        src_chunk = src[start : start + chunk]
        nearest = torch.full(
            (src_chunk.shape[0],), float("inf"), device=src.device, dtype=src.dtype
        )
        for dst_start in range(0, dst.shape[0], chunk):
            distance = torch.cdist(src_chunk, dst[dst_start : dst_start + chunk])
            nearest = torch.minimum(nearest, distance.min(dim=1).values)
        distances.append(nearest)
    return torch.cat(distances) if distances else torch.empty(0, device=src.device)


def _sample(points: torch.Tensor, limit: int) -> torch.Tensor:
    if points.shape[0] <= limit:
        return points
    indices = torch.linspace(0, points.shape[0] - 1, limit, device=points.device).long()
    return points[indices]


def compute_point_metrics(
    gt_points: list[torch.Tensor],
    pred_points: list[torch.Tensor],
    valid_masks: list[torch.Tensor],
    *,
    fscore_thresholds_m: tuple[float, ...] = (1.0, 2.0, 5.0),
    max_fused_points: int = 20_000,
) -> dict[str, float]:
    errors, gt_fused, pred_fused = [], [], []
    for gt, pred, mask in zip(gt_points, pred_points, valid_masks):
        valid = mask & torch.isfinite(gt).all(-1) & torch.isfinite(pred).all(-1)
        if valid.any():
            errors.append(torch.linalg.vector_norm(pred[valid] - gt[valid], dim=-1))
            gt_fused.append(gt[valid])
            pred_fused.append(pred[valid])
    if not errors:
        return {
            "pointmap_mae_m": float("nan"),
            "pointmap_rmse_m": float("nan"),
        }
    error = torch.cat(errors).double()
    metrics = {
        "pointmap_mae_m": float(error.mean().item()),
        "pointmap_rmse_m": float(torch.sqrt((error**2).mean()).item()),
    }
    gt_cloud = _sample(torch.cat(gt_fused).double(), max_fused_points)
    pred_cloud = _sample(torch.cat(pred_fused).double(), max_fused_points)
    pred_to_gt = _nearest_distances(pred_cloud, gt_cloud)
    gt_to_pred = _nearest_distances(gt_cloud, pred_cloud)
    metrics.update(
        {
            "accuracy_m": float(pred_to_gt.mean().item()),
            "completeness_m": float(gt_to_pred.mean().item()),
            "chamfer_l1_m": float(0.5 * (pred_to_gt.mean() + gt_to_pred.mean()).item()),
        }
    )
    for threshold in fscore_thresholds_m:
        label = f"{float(threshold):g}m".replace(".", "p")
        precision = (pred_to_gt <= threshold).double().mean()
        recall = (gt_to_pred <= threshold).double().mean()
        fscore = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
        metrics[f"precision_{label}"] = float(precision.item())
        metrics[f"recall_{label}"] = float(recall.item())
        metrics[f"fscore_{label}"] = float(fscore.item())
    return metrics
