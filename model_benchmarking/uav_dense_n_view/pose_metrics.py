"""Pose metrics for already aligned camera-to-world trajectories."""

import torch


def _rotation_error_deg(gt_rotation: torch.Tensor, pred_rotation: torch.Tensor):
    relative = gt_rotation.transpose(-1, -2) @ pred_rotation
    cosine = ((torch.diagonal(relative, dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cosine))


def compute_pose_metrics(
    gt_poses: torch.Tensor,
    pred_poses: torch.Tensor,
    *,
    suffix: str = "",
) -> dict[str, float]:
    """Compute metrics without performing any internal alignment."""
    gt_poses = torch.as_tensor(gt_poses, dtype=torch.float64)
    pred_poses = torch.as_tensor(pred_poses, dtype=torch.float64)
    translation_error = torch.linalg.vector_norm(
        pred_poses[:, :3, 3] - gt_poses[:, :3, 3], dim=-1
    )
    rotation_error = _rotation_error_deg(gt_poses[:, :3, :3], pred_poses[:, :3, :3])
    return {
        f"ate_mean_m{suffix}": float(translation_error.mean().item()),
        f"ate_rmse_m{suffix}": float(torch.sqrt((translation_error**2).mean()).item()),
        f"rotation_mae_deg{suffix}": float(rotation_error.mean().item()),
    }
