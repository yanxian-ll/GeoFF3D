"""Convert benchmark batches and model outputs to a canonical representation."""

from __future__ import annotations

import torch

from geoff3d.utils.geometry import (
    geotrf,
    inv,
    quaternion_to_rotation_matrix,
    transform_pose_using_quats_and_trans_2_to_1,
)

from .types import SampleData


def _pose_matrix(rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    pose = torch.eye(4, device=rotation.device, dtype=rotation.dtype)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def collect_samples(batch: list[dict], predictions: list[dict]) -> list[SampleData]:
    num_views = len(batch)
    batch_size = batch[0]["img"].shape[0]
    samples = []
    for batch_index in range(batch_size):
        gt_world_to_view0 = inv(batch[0]["camera_pose"][[batch_index]])
        pred_pose0 = _pose_matrix(
            quaternion_to_rotation_matrix(predictions[0]["cam_quats"][[batch_index]])[
                0
            ],
            predictions[0]["cam_trans"][batch_index],
        ).unsqueeze(0)
        pred_world_to_view0 = inv(pred_pose0)
        gt_points, pred_points, gt_depths, pred_depths, masks = [], [], [], [], []
        gt_rays, pred_rays = [], []
        gt_poses, pred_poses = [], []
        for view_index in range(num_views):
            view = batch[view_index]
            pred = predictions[view_index]
            gt_points.append(geotrf(gt_world_to_view0, view["pts3d"][[batch_index]])[0])
            pred_points.append(
                geotrf(pred_world_to_view0, pred["pts3d"][[batch_index]])[0]
            )
            gt_depths.append(view["pts3d_cam"][batch_index, ..., 2])
            pred_depths.append(pred["pts3d_cam"][batch_index, ..., 2])
            gt_rays.append(view["ray_directions_cam"][batch_index])
            pred_rays.append(pred["ray_directions"][batch_index])
            mask = view["valid_mask"][batch_index].bool()
            mask &= torch.isfinite(gt_points[-1]).all(-1)
            mask &= torch.isfinite(pred_points[-1]).all(-1)
            mask &= torch.isfinite(gt_depths[-1]) & (gt_depths[-1] > 0)
            masks.append(mask)

            if view_index == 0:
                eye = torch.eye(3, device=mask.device, dtype=gt_points[-1].dtype)
                zero = torch.zeros(3, device=mask.device, dtype=gt_points[-1].dtype)
                gt_poses.append(_pose_matrix(eye, zero))
            else:
                quat, trans = transform_pose_using_quats_and_trans_2_to_1(
                    batch[0]["camera_pose_quats"][[batch_index]],
                    batch[0]["camera_pose_trans"][[batch_index]],
                    view["camera_pose_quats"][[batch_index]],
                    view["camera_pose_trans"][[batch_index]],
                )
                gt_poses.append(
                    _pose_matrix(quaternion_to_rotation_matrix(quat)[0], trans[0])
                )
            quat, trans = transform_pose_using_quats_and_trans_2_to_1(
                predictions[0]["cam_quats"][[batch_index]],
                predictions[0]["cam_trans"][[batch_index]],
                pred["cam_quats"][[batch_index]],
                pred["cam_trans"][[batch_index]],
            )
            pred_poses.append(
                _pose_matrix(quaternion_to_rotation_matrix(quat)[0], trans[0])
            )

        label = batch[0].get("label", ["unknown"] * batch_size)[batch_index]
        samples.append(
            SampleData(
                scene=str(label),
                gt_points=gt_points,
                pred_points=pred_points,
                gt_depths=gt_depths,
                pred_depths=pred_depths,
                gt_ray_directions=gt_rays,
                pred_ray_directions=pred_rays,
                valid_masks=masks,
                gt_poses=torch.stack(gt_poses),
                pred_poses=torch.stack(pred_poses),
            )
        )
    return samples
