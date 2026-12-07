"""Summarize the four crossed arms; never silently average incomplete panels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

ARMS = ("A_pi3x_sim3", "B_pi3x_ga", "C_geoff3d_sim3", "D_geoff3d_ga")
KEYS = (
    "CD",
    "ATE",
    "GDE_raw_deg",
    "F1",
    "F5",
    "S3D",
    "Sz",
    "seconds",
    "orientation_seconds",
)


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def gravity_error(folder):
    aligned = folder / "eval/gt_cameras.npz"
    raw = folder / "eval/pred_cameras.npz"
    if not aligned.is_file() or not raw.is_file():
        return None
    with np.load(aligned) as a, np.load(raw) as r:
        lookup = {
            str(s): T
            for s, T, valid in zip(r["stems"], r["T_c2w"], r["valid"])
            if valid
        }
        errors = []
        for stem, gt in zip(a["stems"], a["T_c2w"]):
            pred = lookup.get(str(stem))
            if pred is None:
                continue
            # R_c2w.T @ world-up: gravity direction in camera coordinates.
            u, v = pred[2, :3], gt[2, :3]
            cosine = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
            errors.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
        return float(np.mean(errors)) if errors else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("experiments/benchmarking/crossed_metric_depth_enabled"),
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(__file__).with_name("scenes.yaml").read_text())
    scenes = [(d["name"], s) for d in config["datasets"] for s in d["scenes"]]
    rows = []
    partitions = {}
    for arm in ARMS:
        for dataset, scene in scenes:
            folder = args.results_root / arm / dataset / scene
            metrics = read(folder / "eval/metrics.json")
            sidecar = read(folder / "result.json")
            if sidecar:
                signature = [
                    (c["indices"], c["core_indices"], c["overlap_indices"])
                    for c in sidecar["chunks"]
                ]
                scene_key = dataset + "/" + scene
                if scene_key in partitions and partitions[scene_key] != signature:
                    raise ValueError(f"Chunk partition mismatch: {arm}/{scene_key}")
                partitions[scene_key] = signature
            seam = sidecar.get("grid", {}).get("seam_error", {})
            cloud, pose = metrics.get("point_cloud", {}), metrics.get("pose", {})
            rows.append(
                {
                    "arm": arm,
                    "dataset": dataset,
                    "scene": scene,
                    "complete": bool(metrics and (folder / "result.rrd").is_file()),
                    "CD": cloud.get("chamfer_l1"),
                    "ATE": pose.get("ate", {}).get("ate_rmse"),
                    "GDE_raw_deg": gravity_error(folder),
                    "F1": cloud.get("fscore", {}).get("1.0", {}).get("fscore"),
                    "F5": cloud.get("fscore", {}).get("5.0", {}).get("fscore"),
                    "S3D": seam.get("seam_error"),
                    "Sz": seam.get("seam_error_z"),
                    "seconds": read(folder / "processing_time.json").get(
                        "processing_time_seconds"
                    ),
                    "orientation_seconds": (
                        sum(
                            c.get("alignment", {})
                            .get("orientation_initialization", {})
                            .get("seconds", 0.0)
                            for c in sidecar.get("chunks", [])
                        )
                        if sidecar
                        else None
                    ),
                }
            )
    args.results_root.mkdir(parents=True, exist_ok=True)
    with (args.results_root / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Predictor × alignment crossed ablation",
        "",
        "CD/ATE use existing GT-aligned evaluation. GDE uses final raw world poses (no evaluation rotation).",
        "Legacy Pi3X preserves historical conditioning gates; cached depth fields do not prove the model used depth priors.",
        "F1/F5 are fractions. seconds follows existing processing timing (not end-to-end wall time); orientation_seconds is reported separately. Missing values are pending, never zero.",
        "",
        "| Arm | Dataset / scene | Status | " + " | ".join(KEYS) + " |",
        "|---|---|---|" + "---|" * len(KEYS),
    ]
    for row in rows:
        values = ["pending" if row[k] is None else f"{row[k]:.4f}" for k in KEYS]
        lines.append(
            f"| {row['arm']} | {row['dataset']}/{row['scene']} | {'complete' if row['complete'] else 'pending'} | "
            + " | ".join(values)
            + " |"
        )
    lines += [
        "",
        "## Paired scene macro averages",
        "",
        "| Arm | " + " | ".join(KEYS) + " |",
        "|---|" + "---|" * len(KEYS),
    ]
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        values = []
        for key in KEYS:
            valid = [
                r[key]
                for r in selected
                if r["complete"] and r[key] is not None and np.isfinite(r[key])
            ]
            values.append(
                f"{np.mean(valid):.4f}" if len(valid) == len(scenes) else "pending"
            )
        lines.append("| " + arm + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## Paired differences (second minus first)",
        "",
        "Negative CD/ATE/GDE/seam changes indicate improvement; positive F-score changes indicate improvement.",
        "",
        "| Pair | Dataset / scene | " + " | ".join(KEYS) + " |",
        "|---|---|" + "---|" * len(KEYS),
    ]
    lookup = {(r["arm"], r["dataset"], r["scene"]): r for r in rows}
    for first, second in [
        (ARMS[0], ARMS[1]),
        (ARMS[2], ARMS[3]),
        (ARMS[0], ARMS[2]),
        (ARMS[1], ARMS[3]),
    ]:
        for dataset, scene in scenes:
            a, b = lookup[first, dataset, scene], lookup[second, dataset, scene]
            values = []
            for key in KEYS:
                ready = (
                    a["complete"]
                    and b["complete"]
                    and a[key] is not None
                    and b[key] is not None
                )
                ready = ready and np.isfinite(a[key]) and np.isfinite(b[key])
                values.append(f"{b[key] - a[key]:+.4f}" if ready else "pending")
            lines.append(
                f"| {second} - {first} | {dataset}/{scene} | "
                + " | ".join(values)
                + " |"
            )
    (args.results_root / "results.md").write_text("\n".join(lines) + "\n")
    print(args.results_root / "results.md")


if __name__ == "__main__":
    main()
