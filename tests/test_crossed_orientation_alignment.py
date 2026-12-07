import numpy as np
import pytest

from geoff3d.slrf.geometry_align import (
    apply_chunk_pose_alignment,
    estimate_orientation_initialization,
)


def test_orientation_adapter_recovers_tilt_scale_translation_and_all_outputs():
    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, -1] *= np.linalg.det(q)
    centers = rng.normal(size=(8, 3))
    translation = np.array([10.0, -5.0, 3.0])
    refs = {str(i): 2.5 * q @ c + translation for i, c in enumerate(centers)}
    rotations = {str(i): q for i in range(8)}
    cameras = []
    for i, c in enumerate(centers):
        pose = np.eye(4)
        pose[:3, 3] = c
        cameras.append({"stem": str(i), "T_c2w": pose})
    points, _colors, maps, cams, meta = apply_chunk_pose_alignment(
        "orientation_scale_yaw_translation",
        0,
        refs,
        centers,
        np.zeros((8, 3)),
        [centers.reshape(2, 4, 3)],
        cameras,
        list(refs),
        1,
        rotations,
    )
    expected = np.stack(list(refs.values()))
    np.testing.assert_allclose(points, expected, atol=2e-5)
    np.testing.assert_allclose(maps[0].reshape(-1, 3), expected, atol=2e-5)
    np.testing.assert_allclose(
        np.stack([c["T_c2w"][:3, 3] for c in cams]), expected, atol=2e-5
    )
    np.testing.assert_allclose(cams[0]["T_c2w"][:3, :3], q, atol=2e-5)
    composed = meta["scale"] * centers @ np.asarray(meta["R"]).T + meta["t"]
    np.testing.assert_allclose(composed, points, atol=2e-5)
    assert meta["orientation_initialization"]["num_corr"] == 8
    assert meta["valid"]


def test_orientation_initialization_requires_input_matches():
    with pytest.raises(ValueError, match="matched input rotation"):
        estimate_orientation_initialization([], {}, [])


def test_orientation_initialization_uses_matched_priors_and_proper_rotation():
    pose = np.eye(4)
    noisy = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    result, count = estimate_orientation_initialization(
        [{"stem": "a", "T_c2w": pose}],
        {"a": noisy, "unused": np.eye(3)},
        ["a"],
    )
    np.testing.assert_allclose(result, noisy)
    assert count == 1
    assert np.linalg.det(result) == pytest.approx(1.0)


def test_pi3x_policy_enables_actual_pose_and_propagation_gates():
    from types import SimpleNamespace

    from geoff3d.slrf.model_runner import (
        apply_runtime_prior_policy,
        build_prior_overrides,
    )

    policy = {
        "model": "pi3x",
        "pose": "input",
        "ray": "pred",
        "depth": "pred",
        "pi3x_prior_mode": "enabled",
    }
    model = SimpleNamespace(
        geometric_input_config={"overall_prob": 0.0, "cam_prob": 0.0}
    )
    apply_runtime_prior_policy(model, policy)
    assert model.geometric_input_config["overall_prob"] == 1.0
    assert model.geometric_input_config["cam_prob"] == 1.0
    assert "model.task.overall_prob=1.0" in build_prior_overrides("pi3x", policy)
    policy["pose"] = "none"
    apply_runtime_prior_policy(model, policy)
    assert model.geometric_input_config["cam_prob"] == 0.0
    # overall remains enabled so predicted depth/ray priors can be used later.
    assert model.geometric_input_config["overall_prob"] == 1.0


def test_pi3x_legacy_preserves_historical_task_gates():
    from types import SimpleNamespace

    from geoff3d.slrf.model_runner import (
        apply_runtime_prior_policy,
        build_prior_overrides,
    )

    policy = {"model": "pi3x", "pose": "input", "ray": "pred", "depth": "pred"}
    model = SimpleNamespace(
        geometric_input_config={"overall_prob": 0.0, "cam_prob": 0.0}
    )
    apply_runtime_prior_policy(model, policy)
    assert model.geometric_input_config["overall_prob"] == 0.0
    assert model.geometric_input_config["cam_prob"] == 0.0
    overrides = build_prior_overrides("pi3x", policy)
    assert not any("overall_prob" in x or "cam_prob" in x for x in overrides)


def test_propagated_pi3x_depth_and_pose_have_same_units():
    import torch

    from geoff3d.slrf.model_runner import (
        apply_cached_depth_priors_to_views,
        build_depth_prior_cache,
    )

    # Raw predictor depth is 0.16, input-pose depth is 100.2848 metres.
    scale = 626.78
    points = torch.tensor(
        [[[[0.0, 0.0, 0.16], [0.0, 0.0, 0.32]], [[0.0, 0.0, -0.1], [0.0, 0.0, 0.48]]]]
    )
    mask = np.array([[True, False], [True, True]])
    cached = build_depth_prior_cache(
        [{"pts3d_cam": points}], [7], {7}, [mask], depth_scale=scale
    )
    expected = torch.tensor([[[0.16 * scale, 0.0], [0.0, 0.48 * scale]]])
    torch.testing.assert_close(cached[7], expected)
    torch.testing.assert_close(points[0, 0, 0, 2], torch.tensor(0.16))
    views, used = apply_cached_depth_priors_to_views(
        [{}, {}], [7, 8], cached, torch.device("cpu")
    )
    torch.testing.assert_close(views[0]["depthmap"], expected)
    assert used == 1
    assert not views[1]["depth_prior_mask"].any()
    assert not views[1]["depthmap"].any()
    # Before the fix pose/depth was 626.78 times too large.
    pose_baseline_metres = 20.0
    assert pose_baseline_metres / float(cached[7][0, 0, 0]) == pytest.approx(
        (pose_baseline_metres / scale) / 0.16
    )


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_depth_cache_rejects_invalid_scale(scale):
    from geoff3d.slrf.model_runner import build_depth_prior_cache

    with pytest.raises(ValueError, match="depth_scale"):
        build_depth_prior_cache([], [], depth_scale=scale)
