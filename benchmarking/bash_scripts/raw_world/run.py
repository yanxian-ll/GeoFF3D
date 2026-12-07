"""Experiment 2: CPU-only raw-world evaluation of the three crossed-ablation scenes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from geoff3d.slrf.metrics import (
    evaluate_point_cloud_aligned,
    evaluate_pose_aligned,
    json_safe,
)
from geoff3d.slrf.raw_metrics import (
    evaluate_point_cloud_raw,
    evaluate_pose_raw,
    load_saved_world_outputs,
)

ROOT = Path(__file__).resolve().parents[3]
ARMS = ("A_pi3x_sim3", "B_pi3x_ga", "C_geoff3d_sim3", "D_geoff3d_ga")
RAW_COLUMNS = (
    "ATE",
    "CD",
    "Accuracy",
    "Completeness",
    "F1",
    "F5",
    "GDE_deg",
    "Rotation_deg",
    "Scale_bias_pct",
)
ALIGNED_COLUMNS = ("Aligned_ATE", "Aligned_CD", "Aligned_F1", "Aligned_F5")
COLUMNS = RAW_COLUMNS + ALIGNED_COLUMNS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get(data, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def flatten(metrics):
    pose, cloud = metrics["raw"]["pose"], metrics["raw"]["point_cloud"]
    aligned = metrics.get("aligned", {})
    return {
        "ATE": get(pose, "ate", "ate_rmse"),
        "CD": cloud.get("chamfer_l1"),
        "Accuracy": get(cloud, "accuracy_pred_to_gt", "acc_mean"),
        "Completeness": get(cloud, "completeness_gt_to_pred", "comp_mean"),
        "F1": get(cloud, "fscore", "1.0", "fscore"),
        "F5": get(cloud, "fscore", "5.0", "fscore"),
        "GDE_deg": get(pose, "gravity", "gde_deg_mean"),
        "Rotation_deg": get(pose, "rotation", "rot_deg_mean"),
        "Scale_bias_pct": get(pose, "scale", "absolute_bias_percent"),
        "Aligned_ATE": get(aligned, "pose", "ate", "ate_rmse"),
        "Aligned_CD": get(aligned, "point_cloud", "chamfer_l1"),
        "Aligned_F1": get(aligned, "point_cloud", "fscore", "1.0", "fscore"),
        "Aligned_F5": get(aligned, "point_cloud", "fscore", "5.0", "fscore"),
    }


def source_signature(scene, settings):
    paths = [scene / "result.json"] + [
        scene / "eval" / p
        for p in (
            "meta.json",
            "pred_cameras.npz",
            "gt_cameras.npz",
            "pred_points.ply",
            "gt_points.ply",
        )
    ]
    info = [
        {
            "path": str(p.resolve()),
            "bytes": p.stat().st_size,
            "mtime_ns": p.stat().st_mtime_ns,
        }
        for p in paths
    ]
    payload = {
        "schema": "raw_world_experiment_v1",
        "inputs": info,
        "settings": settings,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest(), info


def evaluate_scene(scene, settings):
    meta = read(scene / "eval/meta.json")
    if (
        meta.get("pose_convention") != "T_c2w"
        or meta.get("points_coordinate") != "same_as_pred_cameras"
    ):
        raise ValueError(
            "Missing/unsupported world-frame export metadata; verify coordinates before evaluating."
        )
    stems, poses, valid, gt_cams, pred_points, gt_points = load_saved_world_outputs(
        scene / "eval"
    )
    sidecar = read(scene / "result.json")
    expected = set(map(str, sidecar["stems"]))
    if set(stems) != expected:
        raise ValueError("Export does not cover the full selected input sequence.")
    gt_stems = {c["stem"] for c in gt_cams}
    if gt_stems != expected or not valid.all():
        raise ValueError(
            "Missing valid predicted/reference cameras; full-scene evaluation incomplete."
        )
    kwargs = {
        "thresholds": settings["thresholds"],
        "max_points": settings["max_points"],
        "seed": settings["seed"],
    }
    result = {
        "schema": "raw_world_experiment_v1",
        "scene_dir": meta["scene_dir"],
        "method": meta["method"],
        "num_selected_images": len(expected),
        "prediction_prior_policy": sidecar.get("prior_policy", {}),
        "reference": "Exported unperturbed dataset cameras and sampled RGB-D reference cloud; not independently surveyed truth.",
        "evaluation_frame": "Final exported world frame after inference anchoring; no GT evaluation transform.",
        "raw": {
            "pose": evaluate_pose_raw(stems, poses, valid, gt_cams, settings["seed"]),
            "point_cloud": evaluate_point_cloud_raw(pred_points, gt_points, **kwargs),
        },
    }
    if settings["aligned_comparison"]:
        # Separate diagnostic branch. It never modifies inputs or the raw metrics.
        result["aligned"] = {
            "protocol": "Recomputed using the SAME exported reference cloud and sampling settings as raw evaluation.",
            "pose": evaluate_pose_aligned(stems, poses, valid, gt_cams, rpe_steps=[]),
            "point_cloud": evaluate_point_cloud_aligned(
                pred_points,
                np.zeros((len(pred_points), 3), dtype=np.uint8),
                gt_points,
                settings["thresholds"],
                settings["max_points"],
                settings["max_points"],
                settings["max_align_points"],
                8,
                0.7,
                settings["seed"],
            ),
        }
    if not result["raw"]["pose"]["valid"] or not result["raw"]["point_cloud"]["valid"]:
        raise ValueError("Raw pose or point-cloud evaluation invalid.")
    return result


def format_value(value):
    return f"{value:.4f}" if value is not None and np.isfinite(value) else "pending"


def write_report(rows, out, arms, scene_count):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=("arm", "dataset", "scene", "status", "note") + COLUMNS
        )
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Experiment 2: full-scene raw-world evaluation",
        "",
        "No GT Sim(3), ICP, recentering, or scale correction is applied in the raw branch.",
        "Inference anchoring to noisy input poses is retained. GDE and rotation are in degrees; distances in metres.",
        "CD = mean(pred→ref) + mean(ref→pred). F1/F5 are fractions. Scale_bias_pct is a diagnostic baseline-ratio error, never applied.",
        "Only the three Experiment 1 scenes are included (Town01 uses the exported stride=3 sequence).",
        "",
    ]
    for title, columns in [
        ("Raw-world scene results", RAW_COLUMNS),
        ("Matched-reference aligned comparison", ALIGNED_COLUMNS),
    ]:
        lines += [
            f"## {title}",
            "",
            "| Arm | Dataset / scene | Status | " + " | ".join(columns) + " |",
            "|---|---|---|" + "---|" * len(columns),
        ]
        for row in rows:
            lines.append(
                f"| {row['arm']} | {row['dataset']}/{row['scene']} | {row['status']} | "
                + " | ".join(format_value(row[c]) for c in columns)
                + " |"
            )
        lines += [
            "",
            "### Macro average across all three scenes",
            "",
            "| Arm | " + " | ".join(columns) + " |",
            "|---|" + "---|" * len(columns),
        ]
        for arm in arms:
            selected = [r for r in rows if r["arm"] == arm]
            values = []
            for column in columns:
                # Require every selected method on every scene: no survivor-only comparison.
                paired = len(rows) == len(arms) * scene_count and all(
                    r["status"] == "complete"
                    and r[column] is not None
                    and np.isfinite(r[column])
                    for r in rows
                )
                values.append(
                    format_value(np.mean([r[column] for r in selected]))
                    if paired
                    else "pending"
                )
            lines.append("| " + arm + " | " + " | ".join(values) + " |")
        lines.append("")
    lines += [
        "The aligned comparison is recomputed on the exported reference sample; it may differ from Experiment 1, whose evaluator reloads reference RGB-D.",
        "The dataset reference is not independent survey-grade ground truth. Footprint/prior assumptions remain those of the source reconstruction.",
        "",
    ]
    for row in rows:
        if row["note"]:
            lines.append(
                f"- {row['arm']}/{row['dataset']}/{row['scene']}: {row['note']}"
            )
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=ROOT / "experiments/benchmarking/crossed_metric_depth_enabled",
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "experiments/benchmarking/raw_world"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=ARMS,
        default=["D_geoff3d_ga"],
        help="Methods to report (default: D / GeoFF3D + GA only).",
    )
    parser.add_argument("--max-points", type=int, default=300000)
    parser.add_argument("--max-align-points", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--raw-only",
        action="store_true",
        help="Skip the additional GT-aligned diagnostic branch.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_points <= 0 or args.max_align_points <= 0:
        parser.error("Point budgets must be positive.")
    config = yaml.safe_load(Path(__file__).with_name("scenes.yaml").read_text())
    scenes = [(d["name"], s) for d in config["datasets"] for s in d["scenes"]]
    settings = {
        "thresholds": [0.5, 1.0, 2.0, 5.0],
        "max_points": args.max_points,
        "max_align_points": args.max_align_points,
        "seed": args.seed,
        "aligned_comparison": not args.raw_only,
    }
    rows, failed = [], False
    for arm in args.methods:
        for dataset, scene in scenes:
            source = args.source_root / arm / dataset / scene
            target = args.output_root / arm / dataset / scene / "metrics.json"
            row = dict.fromkeys(COLUMNS)
            row.update(arm=arm, dataset=dataset, scene=scene, status="pending", note="")
            print(
                f"[{'CHECK' if args.dry_run else 'EVAL'}] {arm}/{dataset}/{scene}",
                flush=True,
            )
            try:
                signature, inputs = source_signature(source, settings)
                if args.dry_run:
                    print(f"  source={source}; output={target}")
                    continue
                metrics = read(target) if target.exists() and not args.overwrite else {}
                if metrics.get("source_signature") != signature:
                    metrics = evaluate_scene(source, settings)
                    metrics.update(
                        source_signature=signature, inputs=inputs, settings=settings
                    )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(
                        json.dumps(json_safe(metrics), indent=2), encoding="utf-8"
                    )
                else:
                    print(
                        "  [SKIP] Matching inputs and protocol already evaluated.",
                        flush=True,
                    )
                row.update(flatten(metrics), status="complete")
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                failed = True
                row.update(status="failed", note=str(exc))
                print(f"  [ERROR] {exc}", flush=True)
            rows.append(row)
            if not args.dry_run:
                write_report(rows, args.output_root, args.methods, len(scenes))
    if not args.dry_run:
        print(f"[REPORT] {args.output_root / 'results.md'}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
