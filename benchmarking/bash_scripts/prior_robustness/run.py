"""Run GeoFF3D prior robustness, then export aligned/raw metrics and Markdown tables."""

import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import yaml

from benchmarking.bash_scripts.footprint.run import (
    command_for,
    fingerprint,
    protocol,
    provenance,
    ROOT,
)
from benchmarking.bash_scripts.ours.run_all import iter_scenes
from benchmarking.bash_scripts.prior_robustness.cases import (
    CASES,
    corruption_config,
    expand_cases,
    reference_case,
)
from benchmarking.bash_scripts.prior_robustness.summarize import summarize
from benchmarking.bash_scripts.raw_world.run import evaluate_scene
from geoff3d.slrf.metrics import json_safe


def build_settings(defaults, case, seed, scene_dir, params, checkpoint):
    corruption = corruption_config(defaults["pose_robustness"], case)
    values = {
        **params,
        **protocol("geoff3d", "sequential"),
        "scene_dir": str(scene_dir),
        "checkpoint": str(checkpoint),
        "pose_perturb_seed_offset": seed,
    }
    values.update({f"pose_robustness.{k}": v for k, v in corruption.items()})
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[930001])
    parser.add_argument("--cuda-device", default="0")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "experiments/benchmarking/prior_robustness",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique nonnegative integers.")
    cases = expand_cases(args.cases)
    config = yaml.safe_load(Path(__file__).with_name("scenes.yaml").read_text())
    defaults = yaml.safe_load((ROOT / "configs/slrf.yaml").read_text())
    scenes = list(iter_scenes(config))
    output = args.output_root.expanduser().resolve()
    if args.summary_only:
        return summarize(output, config, cases, args.seeds)
    checkpoint = Path(
        os.environ.get("GEOFF3D_CHECKPOINT", config["methods"]["geoff3d"]["checkpoint"])
    ).expanduser()
    checkpoint = (
        (ROOT / checkpoint).resolve()
        if not checkpoint.is_absolute()
        else checkpoint.resolve()
    )
    print(
        f"[PLAN] {len(cases)} cases × {len(args.seeds)} seeds × {len(scenes)} scenes = {len(cases) * len(args.seeds) * len(scenes)} reconstructions.",
        flush=True,
    )
    failures = False
    for case in cases:
        for seed in args.seeds:
            for dataset, scene, scene_dir, params in scenes:
                folder = output / case / f"seed_{seed}" / dataset / scene
                settings = build_settings(
                    defaults, case, seed, scene_dir.resolve(), params, checkpoint
                )
                settings["device"] = f"cuda:{args.cuda_device}"
                cmd = command_for(settings, folder, args.cuda_device)
                print("[RUN] " + shlex.join(cmd), flush=True)
                if args.dry_run:
                    if not checkpoint.is_file() or not scene_dir.is_dir():
                        failures = True
                        print("[ERROR] Missing scene or checkpoint.", flush=True)
                    continue
                state = {
                    "schema": "prior_robustness_run_v1",
                    "case": case,
                    "reference_case": reference_case(case),
                    "seed": seed,
                    "protocol": settings,
                    "defaults": defaults,
                    "command": cmd,
                    "state": "running",
                }
                try:
                    signature = fingerprint(
                        {"settings": settings, "defaults": defaults}, checkpoint
                    )
                    previous_path = folder / "run_state.json"
                    previous = (
                        json.loads(previous_path.read_text())
                        if previous_path.exists()
                        else {}
                    )
                    files = (
                        "result.json",
                        "result.rrd",
                        "eval/metrics.json",
                        "raw_metrics.json",
                        "prior_robustness.json",
                    )
                    if (
                        not args.overwrite
                        and previous.get("state") == "complete"
                        and previous.get("signature") == signature
                        and all((folder / p).is_file() for p in files)
                    ):
                        print("[SKIP] Matching completed case/seed/scene.", flush=True)
                        continue
                    folder.mkdir(parents=True, exist_ok=True)
                    state.update(signature=signature, provenance=provenance(checkpoint))
                    previous_path.write_text(json.dumps(state, indent=2))
                    start = time.perf_counter()
                    process = subprocess.run(cmd, cwd=ROOT, check=False)
                    state.update(
                        return_code=process.returncode,
                        wall_seconds=time.perf_counter() - start,
                    )
                    if process.returncode:
                        state.update(
                            state="failed",
                            error=f"Reconstruction exited {process.returncode}; inspect logs/pipeline.log.",
                        )
                        failures = True
                    else:
                        raw = evaluate_scene(
                            folder,
                            {
                                "thresholds": [0.5, 1.0, 2.0, 5.0],
                                "max_points": 300000,
                                "seed": 0,
                                "aligned_comparison": False,
                            },
                        )
                        (folder / "raw_metrics.json").write_text(
                            json.dumps(json_safe(raw), indent=2)
                        )
                        state["state"] = "complete"
                except (OSError, ValueError, KeyError, RuntimeError) as exc:
                    failures = True
                    state.update(state="failed", error=str(exc))
                    print(f"[ERROR] {exc}", flush=True)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "run_state.json").write_text(json.dumps(state, indent=2))
                summarize(output, config, cases, args.seeds)
    if not args.dry_run:
        failures = bool(summarize(output, config, cases, args.seeds)) or failures
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
