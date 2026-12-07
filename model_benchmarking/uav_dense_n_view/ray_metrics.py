"""Camera-frame ray-direction angular error metrics."""

import torch


def compute_ray_metrics(
    gt_ray_directions: list[torch.Tensor],
    pred_ray_directions: list[torch.Tensor],
    valid_masks: list[torch.Tensor],
) -> dict[str, float]:
    angular_errors = []
    for gt, pred, mask in zip(gt_ray_directions, pred_ray_directions, valid_masks):
        valid = mask & torch.isfinite(gt).all(-1) & torch.isfinite(pred).all(-1)
        if not valid.any():
            continue
        gt_unit = torch.nn.functional.normalize(gt[valid].double(), dim=-1)
        pred_unit = torch.nn.functional.normalize(pred[valid].double(), dim=-1)
        cosine = (gt_unit * pred_unit).sum(-1).clamp(-1.0, 1.0)
        angular_errors.append(torch.rad2deg(torch.acos(cosine)))

    if not angular_errors:
        return {
            "ray_angle_mean_deg": float("nan"),
            "ray_angle_rmse_deg": float("nan"),
            "ray_angle_median_deg": float("nan"),
        }

    error = torch.cat(angular_errors)
    return {
        "ray_angle_mean_deg": float(error.mean().item()),
        "ray_angle_rmse_deg": float(torch.sqrt((error**2).mean()).item()),
        "ray_angle_median_deg": float(torch.median(error).item()),
    }
