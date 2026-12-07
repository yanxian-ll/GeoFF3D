"""Paired-seed prior robustness summaries, including failures and raw-world metrics."""

import csv
import json
from pathlib import Path

import numpy as np

from benchmarking.bash_scripts.ours.run_all import iter_scenes
from benchmarking.bash_scripts.prior_robustness.cases import CASES, reference_case

QUALITY = (
    "Raw_ATE",
    "Raw_CD",
    "GDE_deg",
    "Raw_F5",
    "Aligned_ATE",
    "Aligned_CD",
    "Aligned_F5",
    "S3D",
    "Sz",
)
DIAGNOSTICS = (
    "Retained_T_pct",
    "Retained_R_pct",
    "Scale_bias_pct",
    "Failed_anchors",
    "Reconstruction_s",
    "Wall_s",
)
COLUMNS = QUALITY + DIAGNOSTICS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get(data, *keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def compatible_reference(case, state, reference):
    """Only this condition's declared corruption fields may differ from its reference."""
    allowed = {f"pose_robustness.{k}" for k in CASES[case]}
    a, b = state.get("protocol", {}), reference.get("protocol", {})
    if {k for k in set(a) | set(b) if a.get(k) != b.get(k)} - allowed:
        return False
    return state.get("defaults") == reference.get("defaults") and state.get(
        "provenance"
    ) == reference.get("provenance")


def collect(folder, case, seed, dataset, scene):
    row = dict.fromkeys(COLUMNS)
    row.update(
        case=case,
        reference=reference_case(case),
        seed=seed,
        dataset=dataset,
        scene=scene,
        status="pending",
        note="",
    )
    state = {}
    try:
        state = read(folder / "run_state.json")
        row["status"] = state["state"]
        if state["state"] != "complete":
            row["note"] = state.get("error", f"Run state={state['state']}")
            return row, state
        raw = read(folder / "raw_metrics.json")["raw"]
        aligned = read(folder / "eval/metrics.json")
        sidecar = read(folder / "result.json")
        corruption = read(folder / "prior_robustness.json")
        timing = read(folder / "reconstruction_time.json")
        if (
            corruption["schema"] != "independent_prior_corruption_v1"
            or corruption["seed"] != seed
        ):
            raise ValueError("Corruption protocol/seed mismatch.")
        if not all(
            (
                get(raw, "pose", "valid"),
                get(raw, "point_cloud", "valid"),
                get(aligned, "pose", "valid"),
                get(aligned, "point_cloud", "valid"),
            )
        ):
            raise ValueError("Invalid raw or aligned evaluation.")
        n = corruption["num_cameras"]
        row.update(
            Raw_ATE=get(raw, "pose", "ate", "ate_rmse"),
            Raw_CD=get(raw, "point_cloud", "chamfer_l1"),
            GDE_deg=get(raw, "pose", "gravity", "gde_deg_mean"),
            Raw_F5=get(raw, "point_cloud", "fscore", "5.0", "fscore"),
            Aligned_ATE=get(aligned, "pose", "ate", "ate_rmse"),
            Aligned_CD=get(aligned, "point_cloud", "chamfer_l1"),
            Aligned_F5=get(aligned, "point_cloud", "fscore", "5.0", "fscore"),
            S3D=get(sidecar, "grid", "seam_error", "seam_error"),
            Sz=get(sidecar, "grid", "seam_error", "seam_error_z"),
            Retained_T_pct=100 * corruption["num_translation_available"] / n,
            Retained_R_pct=100 * corruption["num_rotation_available"] / n,
            Scale_bias_pct=get(raw, "pose", "scale", "absolute_bias_percent"),
            Failed_anchors=sum(
                not c["alignment"].get("valid", False) for c in sidecar["chunks"]
            ),
            Reconstruction_s=timing["seconds"],
            Wall_s=state.get("wall_seconds"),
        )
        if row["Failed_anchors"]:
            row["note"] = (
                "Some chunks had invalid input-anchor solves; count retained rather than silently repaired."
            )
    except FileNotFoundError as exc:
        row.update(status="pending", note=f"Missing {Path(exc.filename).name}")
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        row.update(status="failed", note=str(exc))
    return row, state


def fmt(value):
    return f"{value:.4f}" if value is not None and np.isfinite(value) else "pending"


def macro_by_seed(rows, case, seeds, scene_count, key):
    values = []
    for seed in seeds:
        selected = [r for r in rows if r["case"] == case and r["seed"] == seed]
        if len(selected) != scene_count or any(
            r["status"] != "complete" or r[key] is None or not np.isfinite(r[key])
            for r in selected
        ):
            return None
        values.append(float(np.mean([r[key] for r in selected])))
    return values


def mean_std(values):
    if values is None:
        return "pending"
    sd = fmt(np.std(values, ddof=1)) if len(values) > 1 else "n/a"
    return f"{fmt(np.mean(values))} ± {sd}"


def summarize(root, config, cases, seeds):
    root = Path(root)
    scenes = list(iter_scenes(config))
    rows, states = [], {}
    for case in cases:
        for seed in seeds:
            for dataset, scene, _path, _params in scenes:
                row, state = collect(
                    root / case / f"seed_{seed}" / dataset / scene,
                    case,
                    seed,
                    dataset,
                    scene,
                )
                rows.append(row)
                states[(case, seed, dataset, scene)] = state
    lookup = {(r["case"], r["seed"], r["dataset"], r["scene"]): r for r in rows}
    for key, row in lookup.items():
        case, seed, dataset, scene = key
        ref_key = (reference_case(case), seed, dataset, scene)
        if (
            row["status"] == "complete"
            and case != "baseline"
            and ref_key in lookup
            and lookup[ref_key]["status"] == "complete"
            and not compatible_reference(case, states[key], states[ref_key])
        ):
            row.update(
                status="incomparable",
                note="Reference differs in undeclared settings, defaults, checkpoint or implementation.",
            )
    root.mkdir(parents=True, exist_ok=True)
    with (root / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=(
                "case",
                "reference",
                "seed",
                "dataset",
                "scene",
                "status",
                "note",
            )
            + COLUMNS,
        )
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Experiment 4: GeoFF3D GNSS/IMU prior robustness",
        "",
        "New independent-noise baseline: orientation rotates camera axes only, never camera centers. Do not mix with legacy experiments.",
        "All conditions use predicted sequential footprints and the full GeoFF3D GA backend. Hidden measurements are masked in the network and excluded from registration/recentering.",
        "Missing positions used for partition bookkeeping are interpolated only from retained noisy observations; images are not dropped.",
        "Distances: metres. GDE: degrees. F5: fractions. Retained percentages and scale bias: percent.",
        "Statistics: mean ± sample SD across seeds after macro-averaging the three scenes per seed; one seed gives SD=n/a.",
        "No survivor-only averages: if any selected scene/seed fails, that case's macro metric is pending.",
        "",
        "## Conditions and completion",
        "",
        "| Case | Reference | Changes from default corruption | Complete / planned | Failed / incomparable | Pending / running |",
        "|---|---|---|---|---|---|",
    ]
    for case in cases:
        selected = [r for r in rows if r["case"] == case]
        counts = {
            s: sum(r["status"] == s for r in selected)
            for s in ("complete", "failed", "incomparable", "pending", "running")
        }
        lines.append(
            f"| {case} | {reference_case(case)} | {json.dumps(CASES[case])} | {counts['complete']}/{len(selected)} | {counts['failed']}/{counts['incomparable']} | {counts['pending']}/{counts['running']} |"
        )
    for title, columns in [
        ("Three-scene macro results across seeds", QUALITY),
        ("Availability and efficiency", DIAGNOSTICS),
    ]:
        lines += [
            "",
            f"## {title}",
            "",
            "| Case | " + " | ".join(columns) + " |",
            "|---|" + "---|" * len(columns),
        ]
        for case in cases:
            values = [
                mean_std(macro_by_seed(rows, case, seeds, len(scenes), k))
                for k in columns
            ]
            lines.append("| " + case + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "## Paired change: condition minus its reference (same seed/scenes)",
        "",
        "correlated_rp3 uses roll_pitch_3deg as reference, isolating correlation from rotation amplitude.",
        "",
        "| Case | Reference | " + " | ".join(QUALITY) + " |",
        "|---|---|" + "---|" * len(QUALITY),
    ]
    for case in cases:
        if case == "baseline":
            continue
        values = []
        for key in QUALITY:
            current = macro_by_seed(rows, case, seeds, len(scenes), key)
            reference = macro_by_seed(
                rows, reference_case(case), seeds, len(scenes), key
            )
            values.append(
                mean_std(np.asarray(current) - np.asarray(reference))
                if current is not None and reference is not None
                else "pending"
            )
        lines.append(
            f"| {case} | {reference_case(case)} | " + " | ".join(values) + " |"
        )
    lines += [
        "",
        "## Scene/seed results",
        "",
        "| Case | Seed | Dataset / scene | Status | " + " | ".join(COLUMNS) + " |",
        "|---|---|---|---|" + "---|" * len(COLUMNS),
    ]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['seed']} | {r['dataset']}/{r['scene']} | {r['status']} | "
            + " | ".join(fmt(r[k]) for k in COLUMNS)
            + " |"
        )
    lines += [
        "",
        "Aligned metrics use the existing evaluator's reloaded RGB-D reference sample; raw metrics use exported reference geometry. These are separate protocols, not a strictly matched raw/aligned ICP ablation.",
        "All reference data is dataset RGB-D/cameras, not independently surveyed ground truth. Bias/drift settings are synthetic, not validated onboard sensor logs.",
        "",
    ]
    for r in rows:
        if r["note"]:
            lines.append(
                f"- {r['case']}/seed_{r['seed']}/{r['dataset']}/{r['scene']}: {r['note']}"
            )
    (root / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] {root / 'results.md'}", flush=True)
    return int(any(r["status"] != "complete" for r in rows))
