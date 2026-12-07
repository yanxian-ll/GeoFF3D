import torch

from model_benchmarking.uav_dense_n_view.depth_metrics import compute_depth_metrics
from model_benchmarking.uav_dense_n_view.relative_metrics import (
    compute_relative_depth_metrics,
)


def test_metric_depth_uses_points_alignment_scale():
    gt = [torch.tensor([[2.0, 4.0]])]
    pred = [torch.tensor([[0.02, 0.04]])]
    mask = [torch.ones_like(gt[0], dtype=torch.bool)]

    metrics = compute_depth_metrics(gt, pred, mask, pred_to_gt_scale=100.0)

    assert metrics["depth_mae_m"] < 1e-12
    assert metrics["depth_rmse_m"] < 1e-12


def test_relative_depth_matches_relative_pointmap_scale_normalization():
    gt_points = [torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]])]
    pred_points = [gt_points[0] * 0.01]
    gt_depths = [gt_points[0][..., 2]]
    pred_depths = [pred_points[0][..., 2]]
    masks = [torch.ones_like(gt_depths[0], dtype=torch.bool)]

    metrics = compute_relative_depth_metrics(
        gt_depths, pred_depths, gt_points, pred_points, masks
    )

    assert metrics["relative_depth_mae"] < 1e-12
    assert metrics["relative_depth_rmse"] < 1e-12
    assert metrics["relative_depth_delta_1p03"] == 1.0
