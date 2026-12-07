"""Run paired footprint-source ablations without changing each model's backend."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from benchmarking.bash_scripts.footprint.summarize import summarize
from benchmarking.bash_scripts.ours.run_all import hydra_value, iter_scenes

ROOT = Path(__file__).resolve().parents[3]
MODELS = ("geoff3d", "pi3x", "vggt")
MODES = ("prior", "sequential")


def protocol(model, mode):
    settings = {
        "model": model,
        "footprint_estimation": mode,
        "footprint_axes": "xy",
        "spatial_partition": "footprint_tree",
        "chunk_order": "spatial_center_bfs",
        "max_chunk_size": 30,
        "min_chunk_size": 8,
        "max_chunks": 0,
        "num_views": 0,
        "start": 0,
        "max_image_size": 518,
        "post_chunk_align": True,
        "compute_seam_error": True,
        "pose_perturb": True,
        "pose_perturb_xy_std": 0.5,
        "pose_perturb_z_std": 0.8,
        "pose_perturb_yaw_std_deg": 1.0,
        "pose_perturb_xy_max": 2.0,
        "pose_perturb_z_max": 2.0,
        "pose_perturb_yaw_max_deg": 3.0,
        "pose_perturb_seed_offset": 930001,
        "inference_seed": 0,
        "depth_conf_filter": True,
        "conf_quantile": 0.25,
        "pose_prior": "none",
        "translation_prior": "none",
        "rotation_prior": "none",
        "ray_prior": "pred",
        "depth_prior": "pred",
        "pi3x_prior_mode": "enabled",
        "bundle_adjustment": False,
        "gsplat_refine": False,
        "render_dom": False,
        "export_tsdf_mesh": False,
    }
    if model == "geoff3d":
        settings.update(
            align="scale_yaw_translation",
            post_chunk_align_mode="yaw_translation",
            translation_prior="input",
            rotation_prior="input",
        )
    elif model == "pi3x":
        # Match Experiment 1 arm A, including full-Sim(3) hierarchical alignment.
        settings.update(align="sim3", post_chunk_align_mode="sim3", pose_prior="input")
    elif model == "vggt":
        settings.update(
            align="sim3",
            post_chunk_align_mode="rigid",
            ray_prior="none",
            depth_prior="none",
        )
    else:
        raise ValueError(f"Unsupported model: {model}")
    return settings


def provenance(checkpoint):
    checkpoint = Path(checkpoint)
    stat = checkpoint.stat()
    code_paths = [
        "scripts/run_slrf.py",
        "configs/slrf.yaml",
        "geoff3d/slrf/footprint_estimation.py",
        "geoff3d/slrf/model_runner.py",
        "geoff3d/slrf/geometry_align.py",
        "geoff3d/slrf/chunking.py",
        "geoff3d/slrf/prior_robustness.py",
        "geoff3d/slrf/scene_io.py",
        "geoff3d/slrf/rrd_writer.py",
        "geoff3d/slrf/raw_metrics.py",
        "geoff3d/slrf/metrics.py",
    ]
    return {
        "checkpoint": {
            "path": str(checkpoint),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        },
        "implementation": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in code_paths
        },
    }


def fingerprint(settings, checkpoint):
    value = {"protocol": settings, **provenance(checkpoint)}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def command_for(settings, output, device):
    values = {
        **settings,
        "output_path": str(output),
        "device": f"cuda:{device}",
        "hydra.run.dir": str(output),
        "hydra.job.chdir": False,
    }
    return [sys.executable, str(ROOT / "scripts/run_slrf.py")] + [
        f"{key}={hydra_value(value)}" for key, value in values.items()
    ]


def completed(folder, signature):
    state_path = folder / "run_state.json"
    if not state_path.is_file():
        return False
    state = json.loads(state_path.read_text())
    files = (
        "result.json",
        "result.rrd",
        "eval/metrics.json",
        "footprint_time.json",
        "reconstruction_time.json",
    )
    return (
        state.get("state") == "complete"
        and state.get("signature") == signature
        and all((folder / f).is_file() for f in files)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", choices=MODELS, default=["geoff3d", "pi3x"]
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--cuda-device", default="0")
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "experiments/benchmarking/footprint"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(__file__).with_name("scenes.yaml").read_text())
    scenes = list(iter_scenes(config))
    out = args.output_root.expanduser().resolve()
    if args.summary_only:
        return summarize(out, config, args.methods, args.modes)
    failed = False
    for model in args.methods:
        raw_checkpoint = os.environ.get(
            f"{model.upper()}_CHECKPOINT", config["methods"][model]["checkpoint"]
        )
        checkpoint = Path(raw_checkpoint).expanduser()
        checkpoint = (
            (ROOT / checkpoint).resolve()
            if not checkpoint.is_absolute()
            else checkpoint.resolve()
        )
        for mode in args.modes:
            for dataset, scene_name, scene_dir, params in scenes:
                folder = out / f"{model}_{mode}" / dataset / scene_name
                settings = {
                    **params,
                    **protocol(model, mode),
                    "checkpoint": str(checkpoint),
                    "scene_dir": str(scene_dir.resolve()),
                }
                # Snapshot the unchanged Hydra defaults as well as explicit experiment controls.
                resolved = {
                    **yaml.safe_load((ROOT / "configs/slrf.yaml").read_text()),
                    **settings,
                    "device": f"cuda:{args.cuda_device}",
                }
                cmd = command_for(settings, folder, args.cuda_device)
                print("[RUN] " + shlex.join(cmd), flush=True)
                if args.dry_run:
                    if not checkpoint.is_file() or not scene_dir.is_dir():
                        failed = True
                        print(
                            "[ERROR] Missing checkpoint or scene directory.", flush=True
                        )
                    continue
                state = {
                    "schema": "footprint_experiment_v1",
                    "protocol": resolved,
                    "command": cmd,
                    "state": "running",
                }
                try:
                    signature = fingerprint(resolved, checkpoint)
                    if not args.overwrite and completed(folder, signature):
                        print(
                            f"[SKIP] {model}/{mode}/{dataset}/{scene_name}", flush=True
                        )
                        continue
                    folder.mkdir(parents=True, exist_ok=True)
                    state["signature"] = signature
                    state["provenance"] = provenance(checkpoint)
                    (folder / "run_state.json").write_text(json.dumps(state, indent=2))
                    start = time.perf_counter()
                    result = subprocess.run(cmd, cwd=ROOT, check=False)
                    state.update(
                        return_code=result.returncode,
                        wall_seconds=time.perf_counter() - start,
                        state="complete" if result.returncode == 0 else "failed",
                    )
                    if result.returncode:
                        failed = True
                except (OSError, ValueError) as exc:
                    failed = True
                    state.update(state="failed", error=str(exc))
                    print(f"[ERROR] {exc}", flush=True)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "run_state.json").write_text(json.dumps(state, indent=2))
                summarize(out, config, args.methods, args.modes)
    if not args.dry_run:
        failed = bool(summarize(out, config, args.methods, args.modes)) or failed
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
