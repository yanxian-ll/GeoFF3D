"""Metric depth errors after the same scale alignment used for pointmaps."""

import torch


def _metrics(gt: torch.Tensor, pred: torch.Tensor):
    valid = torch.isfinite(gt) & torch.isfinite(pred) & (gt > 0) & (pred > 0)
    if not valid.any():
        return {"depth_mae_m": float("nan"), "depth_rmse_m": float("nan")}
    gt, pred = gt[valid].double(), pred[valid].double()
    error = pred - gt
    return {
        "depth_mae_m": float(error.abs().mean().item()),
        "depth_rmse_m": float(torch.sqrt((error**2).mean()).item()),
    }


def compute_depth_metrics(
    gt_depths: list[torch.Tensor],
    pred_depths: list[torch.Tensor],
    valid_masks: list[torch.Tensor],
    *,
    pred_to_gt_scale: float,
) -> dict[str, float]:
    gt_values, pred_values = [], []
    for gt, pred, mask in zip(gt_depths, pred_depths, valid_masks):
        valid = mask & torch.isfinite(gt) & torch.isfinite(pred) & (gt > 0) & (pred > 0)
        gt_values.append(gt[valid])
        pred_values.append(pred[valid] * float(pred_to_gt_scale))
    if not gt_values or sum(x.numel() for x in gt_values) == 0:
        return {"depth_mae_m": float("nan")}
    gt = torch.cat(gt_values)
    pred = torch.cat(pred_values)
    return _metrics(gt, pred)
