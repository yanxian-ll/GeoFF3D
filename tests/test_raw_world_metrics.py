import json

import numpy as np
import pytest

from benchmarking.bash_scripts.raw_world.run import (
    COLUMNS,
    evaluate_scene,
    source_signature,
    write_report,
)
from geoff3d.slrf import metrics
from geoff3d.slrf.raw_metrics import (
    evaluate_point_cloud_raw,
    evaluate_pose_raw,
    scale_bias,
)
from geoff3d.slrf.rrd_writer import save_point_cloud_ply


def camera_fixture():
    centers = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]
    )
    poses = np.tile(np.eye(4), (4, 1, 1))
    poses[:, :3, 3] = centers
    stems = list("abcd")
    gt = [{"stem": s, "T_c2w": p} for s, p in zip(stems, poses)]
    return stems, poses, np.ones(4, dtype=bool), gt


def test_raw_translation_is_not_fitted_away(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Raw evaluation must not fit any GT transform")

    monkeypatch.setattr(metrics, "estimate_similarity_umeyama", forbidden)
    monkeypatch.setattr(metrics, "align_point_cloud_icp", forbidden)
    stems, poses, valid, gt = camera_fixture()
    shifted = poses.copy()
    shifted[:, :3, 3] += [10.0, 0.0, 0.0]
    result = evaluate_pose_raw(stems, shifted, valid, gt)
    assert result["ate"]["ate_rmse"] == pytest.approx(10.0)
    assert result["gravity"]["gde_deg_mean"] == pytest.approx(0.0)
    assert result["scale"]["median_baseline_ratio"] == pytest.approx(1.0)
    assert not result["alignment"]["applied"]
    cloud = evaluate_point_cloud_raw(
        np.array([[10.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]), [1.0, 5.0]
    )
    assert cloud["chamfer_l1"] == pytest.approx(20.0)
    assert cloud["fscore"]["5.0"]["fscore"] == 0.0
    np.testing.assert_array_equal(shifted[:, 0, 3], poses[:, 0, 3] + 10.0)


def test_scale_and_gravity_errors_remain_in_raw_frame():
    stems, poses, valid, gt = camera_fixture()
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    transformed = poses.copy()
    transformed[:, :3, :3] = rotation
    transformed[:, :3, 3] = 2.0 * poses[:, :3, 3] @ rotation.T + [10.0, 0.0, 0.0]
    result = evaluate_pose_raw(stems, transformed, valid, gt)
    assert result["rotation"]["rot_deg_mean"] == pytest.approx(90.0)
    assert result["gravity"]["gde_deg_mean"] == pytest.approx(90.0)
    assert result["scale"]["absolute_bias_percent"] == pytest.approx(100.0)
    expected = np.sqrt(
        np.mean(np.sum((transformed[:, :3, 3] - poses[:, :3, 3]) ** 2, axis=1))
    )
    assert result["ate"]["ate_rmse"] == pytest.approx(expected)
    assert not result["scale"]["applied_to_prediction"]


def test_identical_cloud_and_invalid_data():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    result = evaluate_point_cloud_raw(points, points, [1.0, 5.0])
    assert result["chamfer_l1"] == 0.0
    assert result["fscore"]["1.0"]["fscore"] == 1.0
    invalid = evaluate_point_cloud_raw(np.full((1, 3), np.nan), points, [1.0])
    assert not invalid["valid"]
    assert "chamfer_l1" not in invalid
    assert not scale_bias(np.zeros((3, 3)), np.zeros((3, 3)))["valid"]
    with pytest.raises(ValueError, match="thresholds"):
        evaluate_point_cloud_raw(points, points, [0.0])


def make_export(folder):
    out = folder / "eval"
    out.mkdir(parents=True)
    stems, poses, valid, _ = camera_fixture()
    pred = poses.copy()
    pred[:, 0, 3] += 10.0
    for name, values in [("gt", poses), ("pred", pred)]:
        np.savez(out / f"{name}_cameras.npz", stems=stems, T_c2w=values, valid=valid)
    points = poses[:, :3, 3]
    for name, values in [("gt", points), ("pred", points + [10.0, 0.0, 0.0])]:
        save_point_cloud_ply(
            out / f"{name}_points.ply", values, np.zeros((4, 3), dtype=np.uint8)
        )
    (folder / "result.json").write_text(
        json.dumps({"stems": stems, "prior_policy": {"pose": "input"}})
    )
    (out / "meta.json").write_text(
        json.dumps(
            {
                "pose_convention": "T_c2w",
                "points_coordinate": "same_as_pred_cameras",
                "method": "geoff3d",
                "scene_dir": "/test/scene",
            }
        )
    )


def test_saved_export_evaluation_preserves_sources_and_requires_full_scene(tmp_path):
    make_export(tmp_path)
    settings = {
        "thresholds": [1.0, 5.0],
        "max_points": 100,
        "seed": 0,
        "aligned_comparison": False,
    }
    before, _ = source_signature(tmp_path, settings)
    result = evaluate_scene(tmp_path, settings)
    assert result["raw"]["pose"]["ate"]["ate_rmse"] == pytest.approx(10.0)
    assert "aligned" not in result
    assert before == source_signature(tmp_path, settings)[0]
    (tmp_path / "result.json").write_text(json.dumps({"stems": list("abcde")}))
    assert before != source_signature(tmp_path, settings)[0]
    with pytest.raises(ValueError, match="full selected"):
        evaluate_scene(tmp_path, settings)


def test_report_keeps_partial_panel_pending(tmp_path):
    row = dict.fromkeys(COLUMNS, 1.0)
    row.update(
        arm="D_geoff3d_ga",
        dataset="usegeo",
        scene="dataset1",
        status="complete",
        note="",
    )
    write_report([row], tmp_path, ["D_geoff3d_ga"], 3)
    report = (tmp_path / "results.md").read_text()
    assert "| D_geoff3d_ga | pending" in report


def test_aligned_diagnostic_does_not_change_raw_results(tmp_path):
    make_export(tmp_path)
    settings = {
        "thresholds": [1.0, 5.0],
        "max_points": 100,
        "max_align_points": 100,
        "seed": 0,
        "aligned_comparison": False,
    }
    raw = evaluate_scene(tmp_path, settings)["raw"]
    before = source_signature(tmp_path, settings)[0]
    settings_with_alignment = {**settings, "aligned_comparison": True}
    paired = evaluate_scene(tmp_path, settings_with_alignment)
    assert paired["raw"] == raw
    assert paired["aligned"]["pose"]["ate"]["ate_rmse"] < 1e-6
    assert before == source_signature(tmp_path, settings)[0]
