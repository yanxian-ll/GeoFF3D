import json
from copy import deepcopy
from types import SimpleNamespace

import hydra
import numpy as np
import pytest
import torch
import yaml

from benchmarking.bash_scripts.footprint.run import command_for, ROOT
from benchmarking.bash_scripts.prior_robustness.cases import CASES, expand_cases
from benchmarking.bash_scripts.prior_robustness.run import build_settings
from benchmarking.bash_scripts.prior_robustness.summarize import (
    macro_by_seed,
    mean_std,
    summarize,
)
from geoff3d.slrf.geometry_align import recenter_anchor_from_meta
from geoff3d.slrf.model_runner import filter_views_for_prior_policy
from geoff3d.slrf.pose_perturb import apply_pose_noise_to_matrix, yaw_rotation_matrix
from geoff3d.slrf.prior_robustness import (
    correlated_standard_noise,
    corrupt_scene_priors,
    rotation_noise_matrix,
)
from geoff3d.slrf.rrd_writer import input_pose_centers_by_stem
from geoff3d.slrf.scene_io import load_chunk_views_from_scene


def manifest(n=12):
    cameras = {}
    for i in range(n):
        pose = np.eye(4)
        pose[:3, 3] = [1e5 + i * 10, 2e5 + i % 3, 100 + i]
        cameras[str(i)] = {
            "T_c2w": pose,
            "T_w2c": np.linalg.inv(pose),
            "K": np.eye(3),
            "width": 14,
            "height": 14,
        }
    return {
        "stems": list(cameras),
        "cams": cameras,
        "target_h": 14,
        "target_w": 14,
        "scene_dir": "/test/scene",
    }


def clean_config(**changes):
    return {
        "translation_std": [0.0, 0.0, 0.0],
        "rotation_std_deg": [0.0, 0.0, 0.0],
        **changes,
    }


def test_orientation_error_never_rotates_centers_and_legacy_remains_unchanged():
    meta = manifest()
    original = deepcopy(meta["cams"])
    corrupt_scene_priors(meta, clean_config(rotation_bias_deg=[3.0, 5.0, 20.0]), 10)
    rotation = rotation_noise_matrix([3.0, 5.0, 20.0])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    for stem, camera in meta["cams"].items():
        np.testing.assert_array_equal(
            camera["T_c2w"][:3, 3], original[stem]["T_c2w"][:3, 3]
        )
        np.testing.assert_allclose(camera["T_c2w"][:3, :3], rotation)
        np.testing.assert_array_equal(
            meta["gt_cams"][stem]["T_c2w"], original[stem]["T_c2w"]
        )
    old = apply_pose_noise_to_matrix(original["0"]["T_c2w"], np.zeros(3), 20.0)
    np.testing.assert_allclose(
        old[:3, 3], yaw_rotation_matrix(20.0) @ original["0"]["T_c2w"][:3, 3], rtol=1e-6
    )


def test_bias_drift_and_seed_reproducibility():
    meta = manifest()
    reference = deepcopy(meta["cams"])
    cfg = clean_config(
        translation_bias=[1.0, 2.0, 3.0],
        translation_drift_end=[4.0, 5.0, 6.0],
        rotation_drift_end_deg=[3.0, 4.0, 5.0],
    )
    corrupt_scene_priors(meta, cfg, 10)
    np.testing.assert_allclose(
        meta["cams"]["0"]["T_c2w"][:3, 3] - reference["0"]["T_c2w"][:3, 3],
        [1.0, 2.0, 3.0],
    )
    np.testing.assert_allclose(
        meta["cams"]["11"]["T_c2w"][:3, 3] - reference["11"]["T_c2w"][:3, 3],
        [5.0, 7.0, 9.0],
    )
    np.testing.assert_allclose(
        meta["cams"]["11"]["T_c2w"][:3, :3], rotation_noise_matrix([3.0, 4.0, 5.0])
    )
    a, b = manifest(), manifest()
    config = {"rotation_std_deg": [3.0, 3.0, 1.0]}
    corrupt_scene_priors(a, config, 42)
    corrupt_scene_priors(b, config, 42)
    for stem in a["stems"]:
        np.testing.assert_array_equal(
            a["cams"][stem]["T_c2w"], b["cams"][stem]["T_c2w"]
        )


def test_ar1_has_stationary_variance_and_temporal_correlation():
    values = correlated_standard_noise(12000, np.random.default_rng(2), 0.95)
    assert np.std(values[:, 0]) == pytest.approx(1.0, abs=0.15)
    assert np.corrcoef(values[1:, 0], values[:-1, 0])[0, 1] == pytest.approx(
        0.95, abs=0.03
    )


def test_missing_masks_are_nested_and_hidden_gt_cannot_affect_inference_metadata():
    masks = []
    for ratio in [0.25, 0.5, 0.75]:
        meta = manifest()
        summary = corrupt_scene_priors(
            meta, clean_config(missing_translation=ratio, missing_rotation=ratio), 12
        )
        masks.append(
            {s for s, c in meta["cams"].items() if not c["translation_prior_available"]}
        )
        assert len(masks[-1]) == round(12 * ratio)
        assert summary["num_translation_available"] == 12 - round(12 * ratio)
    assert masks[0] < masks[1] < masks[2]
    a, b = manifest(), manifest()
    for stem in masks[1]:
        b["cams"][stem]["T_c2w"][:3, 3] += 1e8
        b["cams"][stem]["T_c2w"][:3, :3] = rotation_noise_matrix([20.0, 40.0, 60.0])
    cfg = clean_config(missing_translation=0.5, missing_rotation=0.5)
    corrupt_scene_priors(a, cfg, 12)
    corrupt_scene_priors(b, cfg, 12)
    for stem in a["stems"]:
        np.testing.assert_allclose(a["cams"][stem]["T_c2w"], b["cams"][stem]["T_c2w"])


def test_missing_priors_reach_view_masks_wrapper_and_registration(monkeypatch):
    from geoff3d.models.external.geoff3d import GeoFF3DWrapper
    from geoff3d.slrf import scene_io

    meta = manifest()
    corrupt_scene_priors(
        meta, clean_config(missing_translation=0.5, missing_rotation=0.5), 12
    )
    centers = input_pose_centers_by_stem(meta)
    assert len(centers) == 6
    expected_center = np.mean(list(centers.values()), axis=0)
    np.testing.assert_allclose(
        recenter_anchor_from_meta(meta), expected_center, atol=0.01
    )
    # Even a bad bookkeeping placeholder cannot re-enter anchor fitting/recentering.
    for camera in meta["cams"].values():
        if not camera["translation_prior_available"]:
            camera["T_c2w"][:3, 3] = 1e10
    np.testing.assert_allclose(
        recenter_anchor_from_meta(meta), expected_center, atol=0.01
    )
    assert len(input_pose_centers_by_stem(meta)) == 6
    monkeypatch.setattr(
        scene_io, "read_rgb", lambda _path: np.zeros((14, 14, 3), dtype=np.uint8)
    )
    policy = {
        "model": "geoff3d",
        "translation": "input",
        "rotation": "input",
        "ray": "none",
        "depth": "none",
    }
    refs = [{"stem": s, "image_path": "/unused.jpg"} for s in meta["stems"]]
    views, _ = load_chunk_views_from_scene(
        refs,
        meta,
        list(range(12)),
        policy,
        torch.device("cpu"),
        recenter_anchor=expected_center,
    )
    views = filter_views_for_prior_policy(views, policy)
    for stem, view in zip(meta["stems"], views):
        available = meta["cams"][stem]["translation_prior_available"]
        assert view["world_translation_mask"].item() == available
        assert view["world_rotation_mask"].item() == available
        if not available:
            assert not view["world_translation"].any()

    class Capture(torch.nn.Module):
        def forward(self, **kwargs):
            return kwargs

    wrapper = GeoFF3DWrapper.__new__(GeoFF3DWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.geometric_input_config = {
        "world_translation_prob": 1.0,
        "world_rotation_prob": 1.0,
    }
    wrapper.world_translation_prior_jitter = {"enabled": False}
    wrapper.dtype = torch.float32
    wrapper.model = Capture()
    wrapper._convert_outputs = lambda results, _n: results
    wrapper.eval()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    received = wrapper(views)
    assert received["world_translation_mask"].sum().item() == 6
    assert received["world_rotation_mask"].sum().item() == 6
    assert received["world_translation_mask"].shape == (1, 12)


@pytest.mark.parametrize("case", list(CASES))
def test_robustness_commands_compose_and_nested_config_is_mapping(case, tmp_path):
    defaults = yaml.safe_load((ROOT / "configs/slrf.yaml").read_text())
    settings = build_settings(
        defaults, case, 930001, tmp_path, {}, tmp_path / "weights.pth"
    )
    command = command_for(settings, tmp_path / "output", "0")
    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(ROOT / "configs")
    ):
        cfg = hydra.compose(config_name="slrf", overrides=command[2:])
    from omegaconf import OmegaConf

    args = SimpleNamespace(**OmegaConf.to_container(cfg, resolve=False))
    assert args.pose_robustness.get("enabled") is True
    assert cfg.footprint_estimation == "sequential"
    assert cfg.depth_prior == "pred"
    assert cfg.model.model_str == "geoff3d"


def test_case_references_and_incomplete_statistics_are_honest(tmp_path):
    assert expand_cases(["correlated_rp3"]) == [
        "baseline",
        "roll_pitch_3deg",
        "correlated_rp3",
    ]
    assert mean_std([1.0]) == "1.0000 ± n/a"
    rows = [{"case": "baseline", "seed": 1, "status": "complete", "Raw_ATE": 2.0}]
    assert macro_by_seed(rows, "baseline", [1], 3, "Raw_ATE") is None
    folder = tmp_path / "baseline/seed_1/test/scene"
    folder.mkdir(parents=True)
    (folder / "run_state.json").write_text(
        json.dumps({"state": "failed", "error": "insufficient anchors"})
    )
    config = {"datasets": [{"name": "test", "root": "/unused", "scenes": ["scene"]}]}
    assert summarize(tmp_path, config, ["baseline"], [1]) == 1
    assert "insufficient anchors" in (tmp_path / "results.md").read_text()
    assert "| baseline | pending" in (tmp_path / "results.md").read_text()


def test_fewer_than_three_global_anchors_fails_without_restoring_hidden_gt():
    with pytest.raises(ValueError, match="three retained"):
        corrupt_scene_priors(manifest(4), clean_config(missing_translation=0.75), 1)


def test_inference_normalization_and_sampler_do_not_restore_hidden_anchors():
    from geoff3d.models.external.pi3.models.geoff3d import GeoFF3D

    dummy = SimpleNamespace(training=False, _prob=GeoFF3D._prob)
    mask = torch.tensor([[True, False, False, False]])
    sampled = GeoFF3D._sample_mask(
        dummy, 1, 4, torch.device("cpu"), 1.0, "world_translation_mask", 3, mask
    )
    torch.testing.assert_close(sampled, mask)
    t = torch.tensor(
        [[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
    )
    _, center, scale = GeoFF3D._norm_t(None, t, mask)
    t[:, 1:] = 1e8
    _, other_center, other_scale = GeoFF3D._norm_t(None, t, mask)
    torch.testing.assert_close(center, other_center)
    torch.testing.assert_close(scale, other_scale)


def test_all_orientation_observations_can_be_missing_without_hidden_rotation():
    meta = manifest()
    for camera in meta["cams"].values():
        camera["T_c2w"][:3, :3] = rotation_noise_matrix([25.0, 10.0, 70.0])
    summary = corrupt_scene_priors(meta, clean_config(missing_rotation=1.0), 3)
    assert summary["num_translation_available"] == 12
    assert summary["num_rotation_available"] == 0
    for camera in meta["cams"].values():
        np.testing.assert_array_equal(camera["T_c2w"][:3, :3], np.eye(3))
        assert not camera["rotation_prior_available"]
