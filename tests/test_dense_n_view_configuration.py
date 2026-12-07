"""Check that published launchers compose with this repository's models/tasks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import hydra
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["geoff3d", "pi3", "pi3-ft", "vggt", "vggt-ft"])
def test_dense_launchers_compose_existing_models(name, tmp_path):
    capture = tmp_path / "commands.jsonl"
    python = tmp_path / "python3"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['CAPTURE'], 'a') as handle:\n"
        "    handle.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    python.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CAPTURE": str(capture)}
    for key in ("SETTINGS", "ALIGNMENT_METHOD", "BENCHMARK_DATASET"):
        env.pop(key, None)
    subprocess.run(
        ["bash", str(ROOT / f"model_benchmarking/bash_scripts/baselines/{name}.sh"), "0"],
        env=env,
        check=True,
    )
    commands = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(commands) == 4
    with hydra.initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        for views, command in zip((8, 16, 24, 32), commands):
            cfg = hydra.compose(config_name="dense_n_view_benchmark", overrides=command[1:])
            assert cfg.dataset.num_views == views
            assert cfg.model.model_str in {"geoff3d", "pi3", "vggt"}
            assert cfg.alignment_method == ("sim3_yaw" if name == "geoff3d" else "sim3")
            assert cfg.model.task.get("world_translation_prob", 0.0) == (1.0 if name == "geoff3d" else 0.0)
            assert "518" in str(cfg.dataset.resolution_test_a3dreal)
            assert "A3DRealWAI" in cfg.dataset.test_dataset
