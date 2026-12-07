"""Opt-in independent GNSS/IMU corruption and end-to-end prior availability."""

from copy import deepcopy

import numpy as np

from geoff3d.slrf.pose_perturb import _clip_xy, _clone_camera_map, yaw_rotation_matrix


def _vector(config, key, default, nonnegative=False):
    value = np.asarray(config.get(key, default), dtype=np.float64)
    if (
        value.shape != (3,)
        or not np.isfinite(value).all()
        or (nonnegative and (value < 0).any())
    ):
        raise ValueError(
            f"{key} must contain three finite {'nonnegative ' if nonnegative else ''}values."
        )
    return value


def rotation_noise_matrix(angles_deg):
    """World-axis extrinsic XYZ errors: R_error = Rz(yaw) Ry(pitch) Rx(roll)."""
    roll, pitch, yaw = np.radians(angles_deg)
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(roll), -np.sin(roll)],
            [0.0, np.sin(roll), np.cos(roll)],
        ]
    )
    ry = np.array(
        [
            [np.cos(pitch), 0.0, np.sin(pitch)],
            [0.0, 1.0, 0.0],
            [-np.sin(pitch), 0.0, np.cos(pitch)],
        ]
    )
    return yaw_rotation_matrix(np.degrees(yaw)) @ ry @ rx


def correlated_standard_noise(n, rng, rho):
    """Stationary AR(1): marginal std=1 before clipping; correlation per selected frame."""
    values = rng.normal(size=(n, 3))
    for i in range(1, n):
        values[i] = rho * values[i - 1] + np.sqrt(1.0 - rho**2) * values[i]
    return values


def corrupt_scene_priors(meta, config, seed):
    """Preserve clean reference cameras; sanitize missing observations before inference.

    Missing translations are interpolated from retained NOISY observations for
    partition bookkeeping only. Both model masks and alignment selectors exclude
    them. Missing rotations use identity placeholders, never hidden reference R.
    """
    stems = list(map(str, meta["stems"]))
    if not stems:
        raise ValueError("Prior corruption requires selected frames.")
    original = _clone_camera_map(meta.get("gt_cams", meta.get("cams", {})))
    if any(s not in original for s in stems):
        raise ValueError(
            "Prior corruption requires an original camera for every selected frame."
        )
    t_std = _vector(config, "translation_std", [0.5, 0.5, 0.8], True)
    r_std = _vector(config, "rotation_std_deg", [0.0, 0.0, 1.0], True)
    r_clip = _vector(config, "rotation_clip_deg", [0.0, 0.0, 3.0], True)
    t_bias = _vector(config, "translation_bias", [0.0, 0.0, 0.0])
    r_bias = _vector(config, "rotation_bias_deg", [0.0, 0.0, 0.0])
    t_drift = _vector(config, "translation_drift_end", [0.0, 0.0, 0.0])
    r_drift = _vector(config, "rotation_drift_end_deg", [0.0, 0.0, 0.0])
    rho = float(config.get("correlation", 0.0))
    missing_t = float(config.get("missing_translation", 0.0))
    missing_r = float(config.get("missing_rotation", 0.0))
    xy_max, z_max = (
        float(config.get("translation_xy_max", 2.0)),
        float(config.get("translation_z_max", 2.0)),
    )
    if not 0 <= rho < 1 or not 0 <= missing_t < 1 or not 0 <= missing_r <= 1:
        raise ValueError(
            "correlation and missing_translation must be in [0,1); missing_rotation in [0,1]."
        )
    if not np.isfinite([xy_max, z_max]).all() or min(xy_max, z_max) < 0:
        raise ValueError(
            "Translation clipping thresholds must be finite and nonnegative."
        )
    n = len(stems)
    # Separate streams keep translation, rotation and dropout paired across cases.
    t_noise = (
        correlated_standard_noise(n, np.random.default_rng(seed + 100003), rho) * t_std
    )
    r_noise = (
        correlated_standard_noise(n, np.random.default_rng(seed + 200003), rho) * r_std
    )
    for i in range(n):
        t_noise[i, :2] = _clip_xy(t_noise[i, :2], xy_max)
    if z_max:
        t_noise[:, 2] = np.clip(t_noise[:, 2], -z_max, z_max)
    for axis in range(3):
        if r_clip[axis]:
            r_noise[:, axis] = np.clip(r_noise[:, axis], -r_clip[axis], r_clip[axis])
    progress = np.linspace(0.0, 1.0, n)[:, None]
    # Clipping applies to random disturbances, not the intentional bias/drift.
    t_noise += t_bias + progress * t_drift
    r_noise += r_bias + progress * r_drift
    permutation = np.random.default_rng(seed + 300007).permutation(n)
    t_mask, r_mask = np.ones(n, dtype=bool), np.ones(n, dtype=bool)
    t_mask[permutation[: round(n * missing_t)]] = False
    r_mask[permutation[: round(n * missing_r)]] = False
    if int(t_mask.sum()) < 3:
        raise ValueError(
            "At least three retained translation anchors are required globally; no hidden anchors are restored."
        )
    observed = []
    for i, stem in enumerate(stems):
        pose = np.asarray(original[stem]["T_c2w"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid reference camera for {stem}")
        noisy = pose.copy()
        noisy[:3, :3] = rotation_noise_matrix(r_noise[i]) @ pose[:3, :3]
        noisy[:3, 3] = pose[:3, 3] + t_noise[i]  # Never rotate the camera center.
        observed.append(noisy)
    observed = np.stack(observed)
    available = np.flatnonzero(t_mask)
    # End gaps use the nearest retained center; interior gaps use linear interpolation.
    proxy = np.stack(
        [
            np.interp(np.arange(n), available, observed[available, k, 3])
            for k in range(3)
        ],
        axis=1,
    )
    cameras = {}
    for i, stem in enumerate(stems):
        cam = deepcopy(original[stem])
        pose = observed[i].copy()
        if not t_mask[i]:
            pose[:3, 3] = proxy[i]
        if not r_mask[i]:
            pose[:3, :3] = np.eye(3)
        cam.update(
            T_c2w=pose,
            T_w2c=np.linalg.inv(pose),
            translation_prior_available=bool(t_mask[i]),
            rotation_prior_available=bool(r_mask[i]),
        )
        cameras[stem] = cam
    meta["gt_cams"] = original
    meta["cams"] = cameras
    summary = {
        "schema": "independent_prior_corruption_v1",
        "enabled": True,
        "seed": int(seed),
        "config": dict(config),
        "num_cameras": n,
        "num_translation_available": int(t_mask.sum()),
        "num_rotation_available": int(r_mask.sum()),
        "realized_missing_translation": float(1.0 - t_mask.mean()),
        "realized_missing_rotation": float(1.0 - r_mask.mean()),
        "rotation_convention": "world-axis Rz(yaw) Ry(pitch) Rx(roll), left-multiplied onto camera-to-world rotation",
        "translation_convention": "t_noisy=t_reference+noise+bias+drift; orientation does not rotate centers",
        "missing_position_proxy": "Interpolation from retained noisy centers only; excluded from model/registration anchor masks",
        "availability": {
            s: {"translation": bool(t_mask[i]), "rotation": bool(r_mask[i])}
            for i, s in enumerate(stems)
        },
        "samples": [
            {
                "stem": s,
                "translation_error": t_noise[i].tolist(),
                "rotation_error_deg": r_noise[i].tolist(),
            }
            for i, s in enumerate(stems[:20])
        ],
    }
    meta["prior_robustness"] = summary
    return summary
