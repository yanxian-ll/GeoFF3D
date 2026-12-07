"""Report paired prior/sequential footprint quality, structure and timing."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from benchmarking.bash_scripts.crossed.summarize import gravity_error
from benchmarking.bash_scripts.ours.run_all import iter_scenes

QUALITY = ("CD", "ATE", "GDE_deg", "F1", "F5", "S3D", "Sz")
STRUCTURE = (
    "Chunks",
    "Mean_core",
    "Mean_overlap",
    "Valid_edges",
    "Edges",
    "Failed_anchors",
    "Footprint_s",
    "Reconstruction_s",
    "Wall_s",
    "Peak_GiB",
)
COLUMNS = QUALITY + STRUCTURE


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get(value, *keys):
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def pair_compatible(a, b):
    def without_source(protocol):
        return {k: v for k, v in protocol.items() if k != "footprint_estimation"}

    return without_source(a) == without_source(b)


def collect(folder, model, mode, dataset, scene):
    row = dict.fromkeys(COLUMNS)
    row.update(
        model=model,
        footprint=mode,
        dataset=dataset,
        scene=scene,
        status="pending",
        note="",
    )
    try:
        state = read(folder / "run_state.json")
        row["status"] = state["state"]
        if state["state"] != "complete":
            row["note"] = state.get(
                "error", f"Run state={state['state']}; exit={state.get('return_code')}"
            )
            return row, state.get("protocol", {})
        sidecar, metrics = (
            read(folder / "result.json"),
            read(folder / "eval/metrics.json"),
        )
        timing = read(folder / "processing_time.json")
        footprint, reconstruction = (
            read(folder / "footprint_time.json"),
            read(folder / "reconstruction_time.json"),
        )
        if footprint["footprint_estimation"] != mode or footprint["axes"] != "xy":
            raise ValueError(
                "Footprint source or axes differ from the controlled protocol."
            )
        if not get(metrics, "pose", "valid") or not get(
            metrics, "point_cloud", "valid"
        ):
            raise ValueError("Invalid pose or point-cloud evaluation.")
        chunks = sidecar["chunks"]
        if not chunks:
            raise ValueError("No reconstructed chunks.")
        expected = set(sidecar["stems"])
        core = {s for c in chunks for s in c["core_stems"]}
        if core != expected or sidecar["num_pred_cameras"] != len(expected):
            raise ValueError("Incomplete input/core-view coverage.")
        seam = sidecar["grid"].get("seam_error", {})
        memory_values = [
            value
            for value in (
                timing.get("peak_gpu_memory_allocated_mib"),
                footprint.get("peak_gpu_memory_allocated_mib"),
            )
            if value is not None
        ]
        memory = max(memory_values) if memory_values else None
        row.update(
            status="complete",
            CD=get(metrics, "point_cloud", "chamfer_l1"),
            ATE=get(metrics, "pose", "ate", "ate_rmse"),
            GDE_deg=gravity_error(folder),
            F1=get(metrics, "point_cloud", "fscore", "1.0", "fscore"),
            F5=get(metrics, "point_cloud", "fscore", "5.0", "fscore"),
            S3D=seam.get("seam_error"),
            Sz=seam.get("seam_error_z"),
            Chunks=len(chunks),
            Mean_core=float(np.mean([len(c["core_indices"]) for c in chunks])),
            Mean_overlap=float(np.mean([len(c["overlap_indices"]) for c in chunks])),
            Valid_edges=seam.get("num_valid_edges"),
            Edges=seam.get("num_adjacency_edges"),
            Failed_anchors=sum(not c["alignment"].get("valid", False) for c in chunks),
            Footprint_s=footprint["seconds"],
            Reconstruction_s=reconstruction["seconds"],
            Wall_s=state.get("wall_seconds"),
            Peak_GiB=memory / 1024.0 if memory is not None else None,
        )
        if row["Failed_anchors"]:
            row["note"] = (
                "Some chunks used invalid/fallback input-pose anchoring; see count."
            )
        if row["Valid_edges"] != row["Edges"]:
            row["note"] += " Some adjacency edges lack valid seam measurements."
        return row, {**state["protocol"], "__provenance": state.get("provenance")}
    except FileNotFoundError as exc:
        row.update(status="pending", note=f"Missing {Path(exc.filename).name}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        row.update(status="failed", note=str(exc))
    return row, {}


def fmt(value):
    return f"{value:.4f}" if value is not None and np.isfinite(value) else "pending"


def summarize(root, config, methods, modes):
    root = Path(root)
    scenes = list(iter_scenes(config))
    rows, protocols = [], {}
    for model in methods:
        for mode in modes:
            for dataset, scene, _path, _params in scenes:
                row, protocol = collect(
                    root / f"{model}_{mode}" / dataset / scene,
                    model,
                    mode,
                    dataset,
                    scene,
                )
                rows.append(row)
                protocols[(model, mode, dataset, scene)] = protocol
    lookup = {(r["model"], r["footprint"], r["dataset"], r["scene"]): r for r in rows}
    if set(modes) == {"prior", "sequential"}:
        for model in methods:
            for dataset, scene, _path, _params in scenes:
                a, b = (
                    (model, "prior", dataset, scene),
                    (model, "sequential", dataset, scene),
                )
                if all(
                    lookup[k]["status"] == "complete" for k in (a, b)
                ) and not pair_compatible(protocols[a], protocols[b]):
                    for key in (a, b):
                        lookup[key].update(
                            status="incomparable",
                            note="Pair differs in settings beyond footprint_estimation; rerun with matching settings.",
                        )
    root.mkdir(parents=True, exist_ok=True)
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=("model", "footprint", "dataset", "scene", "status", "note")
            + COLUMNS,
        )
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Experiment 3: footprint estimation fairness",
        "",
        "Within each model, only footprint_estimation changes. Both modes use XY partition axes and the same noisy input poses.",
        "prior uses reference depth for partitioning; sequential uses a preliminary model prediction. Network depth inputs use predicted propagation only (VGGT: none).",
        "The procedure is matched; actual footprints, partitions, chunk counts and overlaps need not match across models or sources.",
        "CD/ATE/F-scores are GT-aligned; GDE is in the final raw world frame. Distances are metres; F1/F5 are fractions.",
        "",
    ]
    for title, columns in [
        ("Reconstruction quality", QUALITY),
        ("Partition structure and efficiency", STRUCTURE),
    ]:
        lines += [
            f"## {title}",
            "",
            "| Model | Footprint | Dataset / scene | Status | "
            + " | ".join(columns)
            + " |",
            "|---|---|---|---|" + "---|" * len(columns),
        ]
        for r in rows:
            lines.append(
                f"| {r['model']} | {r['footprint']} | {r['dataset']}/{r['scene']} | {r['status']} | "
                + " | ".join(fmt(r[k]) for k in columns)
                + " |"
            )
        lines += [
            "",
            "### Three-scene macro averages (peak GPU memory: maximum)",
            "",
            "| Model | Footprint | " + " | ".join(columns) + " |",
            "|---|---|" + "---|" * len(columns),
        ]
        for model in methods:
            panel = [r for r in rows if r["model"] == model]
            for mode in modes:
                selected = [r for r in panel if r["footprint"] == mode]
                values = []
                for k in columns:
                    ready = len(panel) == len(scenes) * len(modes) and all(
                        r["status"] == "complete"
                        and r[k] is not None
                        and np.isfinite(r[k])
                        for r in panel
                    )
                    reduce = np.max if k == "Peak_GiB" else np.mean
                    values.append(
                        fmt(reduce([r[k] for r in selected])) if ready else "pending"
                    )
                lines.append(f"| {model} | {mode} | " + " | ".join(values) + " |")
        lines.append("")
    if set(modes) == {"prior", "sequential"}:
        lines += [
            "## Paired change: sequential minus prior",
            "",
            "Negative CD/ATE/GDE/seam/time differences indicate improvement; positive F-score differences indicate improvement.",
            "",
            "| Model | Dataset / scene | "
            + " | ".join(QUALITY + ("Footprint_s", "Reconstruction_s"))
            + " |",
            "|---|---|" + "---|" * (len(QUALITY) + 2),
        ]
        for model in methods:
            for dataset, scene, _path, _params in scenes:
                a, b = (
                    lookup[(model, "prior", dataset, scene)],
                    lookup[(model, "sequential", dataset, scene)],
                )
                vals = []
                for k in QUALITY + ("Footprint_s", "Reconstruction_s"):
                    ready = all(
                        r["status"] == "complete"
                        and r[k] is not None
                        and np.isfinite(r[k])
                        for r in (a, b)
                    )
                    vals.append(fmt(b[k] - a[k]) if ready else "pending")
                lines.append(
                    f"| {model} | {dataset}/{scene} | " + " | ".join(vals) + " |"
                )
    lines += [
        "",
        "Footprint_s includes preliminary model initialization/weight loading for sequential and reference-depth IO for prior.",
        "Reconstruction_s includes loading, footprint setup, inference, alignment and export; excludes GT metric evaluation. Wall_s includes evaluation and process startup.",
        "Valid_edges/Edges refer to seam-measurement adjacency edges, not the hierarchical spanning tree. Mean_overlap is overlap views per chunk.",
        "Dataset RGB-D references are not independent survey-grade truth. Do not mix these fresh paired runs with old prior runs lacking timing/protocol metadata.",
        "",
    ]
    for r in rows:
        if r["note"]:
            lines.append(
                f"- {r['model']}/{r['footprint']}/{r['dataset']}/{r['scene']}: {r['note']}"
            )
    (root / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] {root / 'results.md'}", flush=True)
    return int(any(r["status"] != "complete" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "experiments/benchmarking/footprint",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("geoff3d", "pi3x", "vggt"),
        default=["geoff3d", "pi3x"],
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("prior", "sequential"),
        default=["prior", "sequential"],
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(__file__).with_name("scenes.yaml").read_text())
    return summarize(args.results_root, config, args.methods, args.modes)


if __name__ == "__main__":
    raise SystemExit(main())
