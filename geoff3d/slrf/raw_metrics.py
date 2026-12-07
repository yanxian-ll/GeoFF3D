"""Metrics in the exported world frame; no GT transform is estimated or applied."""

from pathlib import Path

import numpy as np

from geoff3d.slrf.metrics import (
    match_cameras,
    nn_distances,
    rotation_angle_deg,
    summarize,
)
from geoff3d.slrf.rrd_writer import load_point_cloud_ply
from geoff3d.slrf.scene_io import sample_points_and_colors


def load_cameras(path):
    with np.load(path, allow_pickle=False) as data:
        stems = list(map(str, data["stems"].tolist()))
        poses = np.asarray(data["T_c2w"], dtype=np.float64)
        valid = np.asarray(data["valid"], dtype=bool)
    if poses.shape != (len(stems), 4, 4) or valid.shape != (len(stems),):
        raise ValueError(f"Invalid camera array shapes in {path}")
    if len(stems) != len(set(stems)):
        raise ValueError(f"Duplicate camera stems in {path}")
    return stems, poses, valid


def load_saved_world_outputs(eval_dir):
    """Read original exports, never aligned_metrics/* or noisy input poses."""
    eval_dir = Path(eval_dir)
    stems, poses, valid = load_cameras(eval_dir / "pred_cameras.npz")
    gt_stems, gt_poses, gt_valid = load_cameras(eval_dir / "gt_cameras.npz")
    gt_cams = [
        {"stem": stem, "T_c2w": pose}
        for stem, pose, ok in zip(gt_stems, gt_poses, gt_valid)
        if ok and np.isfinite(pose).all()
    ]
    pred_points, _ = load_point_cloud_ply(eval_dir / "pred_points.ply")
    gt_points, _ = load_point_cloud_ply(eval_dir / "gt_points.ply")
    return stems, poses, valid, gt_cams, pred_points, gt_points


def scale_bias(pred_centers, gt_centers, seed=0, max_pairs=10000):
    """Median predicted/GT camera-baseline ratio; diagnostic only, never applied."""
    n = len(pred_centers)
    if n < 2:
        return {"valid": False, "note": "Need at least two matched cameras."}
    if n * (n - 1) // 2 <= max_pairs:
        i, j = np.triu_indices(n, k=1)
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(0, n, size=max_pairs)
        j = (i + rng.integers(1, n, size=max_pairs)) % n
    gt_dist = np.linalg.norm(gt_centers[j] - gt_centers[i], axis=1)
    pred_dist = np.linalg.norm(pred_centers[j] - pred_centers[i], axis=1)
    keep = (gt_dist > 1e-8) & np.isfinite(gt_dist) & np.isfinite(pred_dist)
    if not keep.any():
        return {"valid": False, "note": "No nonzero reference baselines."}
    ratio = float(np.median(pred_dist[keep] / gt_dist[keep]))
    return {
        "valid": True,
        "median_baseline_ratio": ratio,
        "signed_bias_percent": 100.0 * (ratio - 1.0),
        "absolute_bias_percent": 100.0 * abs(ratio - 1.0),
        "num_pairs": int(keep.sum()),
        "max_pairs": max_pairs,
        "seed": seed,
        "applied_to_prediction": False,
    }


def evaluate_pose_raw(stems, poses, valid, gt_cams, seed=0):
    matched, pred, gt = match_cameras(stems, poses, valid, gt_cams)
    result = {
        "valid": bool(len(matched)),
        "num_pred_cameras": len(stems),
        "num_gt_cameras": len(gt_cams),
        "num_matches": len(matched),
        "matched_stems": matched,
        "match_coverage": len(matched) / len(gt_cams) if gt_cams else 0.0,
        "alignment": {"applied": False, "type": "none"},
    }
    if not matched:
        result["note"] = "No valid matched cameras; raw errors unavailable."
        return result
    result["ate"] = summarize(
        np.linalg.norm(pred[:, :3, 3] - gt[:, :3, 3], axis=1), "ate"
    )
    rotations = [rotation_angle_deg(g[:3, :3].T @ p[:3, :3]) for p, g in zip(pred, gt)]
    result["rotation"] = summarize(np.asarray(rotations), "rot_deg")
    # R_c2w.T @ world-up is row 2 of R_c2w.
    up_pred, up_gt = pred[:, 2, :3], gt[:, 2, :3]
    cosine = np.sum(up_pred * up_gt, axis=1) / (
        np.linalg.norm(up_pred, axis=1) * np.linalg.norm(up_gt, axis=1)
    )
    result["gravity"] = summarize(
        np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))), "gde_deg"
    )
    result["scale"] = scale_bias(pred[:, :3, 3], gt[:, :3, 3], seed)
    return result


def sample_world_points(points, max_points, seed):
    if max_points <= 0:
        raise ValueError("max_points must be positive.")
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    return sample_points_and_colors(
        points,
        np.zeros((len(points), 3), dtype=np.uint8),
        max_points=max_points,
        seed=seed,
    )[0]


def evaluate_point_cloud_raw(
    pred_points, gt_points, thresholds, max_points=300000, seed=0
):
    thresholds = [float(t) for t in thresholds]
    if not thresholds or any(not np.isfinite(t) or t <= 0 for t in thresholds):
        raise ValueError("thresholds must be positive finite distances.")
    pred = sample_world_points(pred_points, max_points, seed + 101)
    gt = sample_world_points(gt_points, max_points, seed + 202)
    result = {
        "valid": bool(len(pred) and len(gt)),
        "alignment": {"applied": False, "type": "none"},
        "num_pred_points_eval": len(pred),
        "num_gt_points_eval": len(gt),
        "thresholds": thresholds,
    }
    if not result["valid"]:
        result["note"] = "Missing finite predicted or reference points."
        return result
    forward, _ = nn_distances(pred, gt)
    backward, _ = nn_distances(gt, pred)
    result["accuracy_pred_to_gt"] = summarize(forward, "acc")
    result["completeness_gt_to_pred"] = summarize(backward, "comp")
    # Same convention as existing aligned evaluator: SUM of the two means.
    result["chamfer_l1"] = float(np.mean(forward) + np.mean(backward))
    result["chamfer_l2"] = float(np.mean(forward**2) + np.mean(backward**2))
    result["fscore"] = {}
    for threshold in thresholds:
        precision, recall = (
            float(np.mean(forward <= threshold)),
            float(np.mean(backward <= threshold)),
        )
        fscore = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        result["fscore"][str(threshold)] = {
            "precision": precision,
            "recall": recall,
            "fscore": fscore,
        }
    return result
