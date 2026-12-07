"""Scale diagnostics computed before GT-derived alignment."""

import math

import torch


def compute_scale_metrics(gt_poses: torch.Tensor, pred_poses: torch.Tensor):
    gt = gt_poses[:, :3, 3].double()
    pred = pred_poses[:, :3, 3].double()
    if gt.shape[0] < 2:
        return {
            "scale_relative_error": float("nan"),
            "scale_log_error": float("nan"),
        }
    gt_extent = torch.linalg.vector_norm(gt - gt.mean(0), dim=-1).mean()
    pred_extent = torch.linalg.vector_norm(pred - pred.mean(0), dim=-1).mean()
    if gt_extent <= 1e-12 or pred_extent <= 1e-12:
        ratio = float("nan")
    else:
        ratio = float((pred_extent / gt_extent).item())
    return {
        "scale_relative_error": abs(ratio - 1.0)
        if math.isfinite(ratio)
        else float("nan"),
        "scale_log_error": abs(math.log(ratio))
        if math.isfinite(ratio) and ratio > 0
        else float("nan"),
    }
