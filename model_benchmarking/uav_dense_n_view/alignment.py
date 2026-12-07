"""Common none, Sim(3), and yaw-constrained Sim(3) alignment."""

from __future__ import annotations

import torch

from geoff3d.slrf.geometry_align import (
    estimate_scale_yaw_translation_from_correspondences,
    estimate_similarity_umeyama,
)

from .types import Alignment

ALIGNMENT_METHODS = ("none", "sim3", "sim3_yaw")


def normalize_alignment_method(method: str) -> str:
    method = str(method).lower().strip().replace("-", "_")
    aliases = {"yaw": "sim3_yaw", "similarity": "sim3"}
    method = aliases.get(method, method)
    if method not in ALIGNMENT_METHODS:
        raise ValueError(
            f"Unsupported alignment_method={method!r}; expected {ALIGNMENT_METHODS}"
        )
    return method


def identity_alignment(method: str, device: torch.device) -> Alignment:
    return Alignment(
        method=method,
        scale=1.0,
        rotation=torch.eye(3, device=device, dtype=torch.float64),
        translation=torch.zeros(3, device=device, dtype=torch.float64),
        valid=True,
        num_correspondences=0,
        median_residual_m=0.0,
        inlier_ratio=1.0,
    )


def estimate_alignment(
    pred: torch.Tensor,
    gt: torch.Tensor,
    method: str,
    *,
    seed: int = 0,
    trim_quantile: float = 0.8,
) -> Alignment:
    method = normalize_alignment_method(method)
    pred = torch.as_tensor(pred, dtype=torch.float64).reshape(-1, 3)
    gt = torch.as_tensor(gt, dtype=torch.float64, device=pred.device).reshape(-1, 3)
    finite = torch.isfinite(pred).all(-1) & torch.isfinite(gt).all(-1)
    pred, gt = pred[finite], gt[finite]
    if method == "none":
        return identity_alignment(method, pred.device)

    min_corr = 3 if method == "sim3" else 2
    if pred.shape[0] < min_corr:
        result = identity_alignment(method, pred.device)
        return Alignment(
            **{
                **result.__dict__,
                "valid": False,
                "num_correspondences": int(pred.shape[0]),
            }
        )

    pred_np = pred.cpu().numpy()
    gt_np = gt.cpu().numpy()
    if method == "sim3":
        scale, rotation, translation, valid, _ = estimate_similarity_umeyama(
            pred_np, gt_np, estimate_scale=True
        )
    else:
        scale, rotation, translation, valid, _ = (
            estimate_scale_yaw_translation_from_correspondences(
                pred_np, gt_np, seed=seed
            )
        )

    rotation_t = torch.as_tensor(rotation, device=pred.device, dtype=torch.float64)
    translation_t = torch.as_tensor(
        translation, device=pred.device, dtype=torch.float64
    )
    aligned = float(scale) * (pred @ rotation_t.T) + translation_t
    residual = torch.linalg.vector_norm(aligned - gt, dim=-1)
    if residual.numel():
        cutoff = torch.quantile(residual, float(trim_quantile))
        inliers = residual <= cutoff
        median = float(torch.median(residual).item())
        ratio = float(inliers.double().mean().item())
    else:
        median, ratio = float("nan"), 0.0
    return Alignment(
        method=method,
        scale=float(scale),
        rotation=rotation_t,
        translation=translation_t,
        valid=bool(valid),
        num_correspondences=int(pred.shape[0]),
        median_residual_m=median,
        inlier_ratio=ratio,
    )


def transform_points(points: torch.Tensor, alignment: Alignment) -> torch.Tensor:
    points = torch.as_tensor(points)
    rotation = alignment.rotation.to(device=points.device, dtype=points.dtype)
    translation = alignment.translation.to(device=points.device, dtype=points.dtype)
    return alignment.scale * (points @ rotation.T) + translation


def transform_poses(poses: torch.Tensor, alignment: Alignment) -> torch.Tensor:
    poses = torch.as_tensor(poses).clone()
    rotation = alignment.rotation.to(device=poses.device, dtype=poses.dtype)
    translation = alignment.translation.to(device=poses.device, dtype=poses.dtype)
    poses[..., :3, :3] = rotation @ poses[..., :3, :3]
    poses[..., :3, 3] = alignment.scale * (poses[..., :3, 3] @ rotation.T) + translation
    return poses
