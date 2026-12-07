"""Typed data structures shared by the model benchmark."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Alignment:
    method: str
    scale: float
    rotation: torch.Tensor
    translation: torch.Tensor
    valid: bool
    num_correspondences: int
    median_residual_m: float
    inlier_ratio: float


@dataclass
class SampleData:
    scene: str
    gt_points: list[torch.Tensor]
    pred_points: list[torch.Tensor]
    gt_depths: list[torch.Tensor]
    pred_depths: list[torch.Tensor]
    gt_ray_directions: list[torch.Tensor]
    pred_ray_directions: list[torch.Tensor]
    valid_masks: list[torch.Tensor]
    gt_poses: torch.Tensor
    pred_poses: torch.Tensor
