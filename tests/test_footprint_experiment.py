import json

import hydra
import pytest

from benchmarking.bash_scripts.footprint.run import (
    command_for,
    completed,
    protocol,
    ROOT,
)
from benchmarking.bash_scripts.footprint.summarize import pair_compatible, summarize


@pytest.mark.parametrize("model", ["geoff3d", "pi3x", "vggt"])
def test_source_pair_changes_only_footprint_source(model):
    prior, sequential = protocol(model, "prior"), protocol(model, "sequential")
    assert {k for k in prior if prior[k] != sequential[k]} == {"footprint_estimation"}
    assert pair_compatible(prior, sequential)
    assert prior["footprint_axes"] == sequential["footprint_axes"] == "xy"
    assert not pair_compatible(prior, {**sequential, "depth_prior": "input"})
    assert not pair_compatible(
        {**prior, "__provenance": {"weights": "a"}},
        {**sequential, "__provenance": {"weights": "b"}},
    )


@pytest.mark.parametrize("model", ["geoff3d", "pi3x", "vggt"])
@pytest.mark.parametrize("mode", ["prior", "sequential"])
def test_generated_commands_compose_with_hydra(model, mode, tmp_path):
    settings = {
        **protocol(model, mode),
        "checkpoint": str(tmp_path / "weights.pth"),
        "scene_dir": str(tmp_path),
    }
    command = command_for(settings, tmp_path / "output", "0")
    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(ROOT / "configs")
    ):
        cfg = hydra.compose(config_name="slrf", overrides=command[2:])
    assert cfg.footprint_axes == "xy"
    assert cfg.footprint_estimation == mode
    assert cfg.post_chunk_align_mode == protocol(model, mode)["post_chunk_align_mode"]


def test_resume_requires_success_and_matching_signature(tmp_path):
    for name in [
        "result.json",
        "result.rrd",
        "eval/metrics.json",
        "footprint_time.json",
        "reconstruction_time.json",
    ]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    state = tmp_path / "run_state.json"
    state.write_text(json.dumps({"state": "failed", "signature": "same"}))
    assert not completed(tmp_path, "same")
    state.write_text(json.dumps({"state": "complete", "signature": "same"}))
    assert completed(tmp_path, "same")
    assert not completed(tmp_path, "changed")
    (tmp_path / "footprint_time.json").unlink()
    assert not completed(tmp_path, "same")


def test_failed_rows_are_not_zero_filled_or_macro_averaged(tmp_path):
    folder = tmp_path / "geoff3d_prior/test/scene"
    folder.mkdir(parents=True)
    (folder / "run_state.json").write_text(
        json.dumps({"state": "failed", "error": "no overlap", "protocol": {}})
    )
    config = {"datasets": [{"name": "test", "root": "/unused", "scenes": ["scene"]}]}
    assert summarize(tmp_path, config, ["geoff3d"], ["prior", "sequential"]) == 1
    report = (tmp_path / "results.md").read_text()
    assert "no overlap" in report
    assert "| failed | pending" in report
    assert "| geoff3d | prior | pending" in report


def test_completed_pair_summary_and_protocol_mismatch(tmp_path, monkeypatch):
    from benchmarking.bash_scripts.footprint import summarize as report

    monkeypatch.setattr(report, "gravity_error", lambda _folder: 0.5)
    config = {"datasets": [{"name": "test", "root": "/unused", "scenes": ["scene"]}]}
    for mode in ["prior", "sequential"]:
        folder = tmp_path / f"geoff3d_{mode}/test/scene"
        (folder / "eval").mkdir(parents=True)
        content = {
            "run_state.json": {
                "state": "complete",
                "protocol": protocol("geoff3d", mode),
                "provenance": {"weights": "same"},
                "wall_seconds": 20.0,
            },
            "result.json": {
                "stems": ["a", "b"],
                "num_pred_cameras": 2,
                "chunks": [
                    {
                        "core_stems": ["a", "b"],
                        "core_indices": [0, 1],
                        "overlap_indices": [],
                        "alignment": {"valid": True},
                    }
                ],
                "grid": {
                    "seam_error": {
                        "seam_error": 0.2,
                        "seam_error_z": 0.1,
                        "num_valid_edges": 0,
                        "num_adjacency_edges": 0,
                    }
                },
            },
            "eval/metrics.json": {
                "pose": {"valid": True, "ate": {"ate_rmse": 1.0}},
                "point_cloud": {
                    "valid": True,
                    "chamfer_l1": 2.0,
                    "fscore": {"1.0": {"fscore": 0.5}, "5.0": {"fscore": 0.9}},
                },
            },
            "footprint_time.json": {
                "footprint_estimation": mode,
                "axes": "xy",
                "seconds": 2.0,
                "peak_gpu_memory_allocated_mib": 2048.0,
            },
            "reconstruction_time.json": {"seconds": 18.0},
            "processing_time.json": {"peak_gpu_memory_allocated_mib": 1024.0},
        }
        for name, value in content.items():
            (folder / name).write_text(json.dumps(value))
    assert summarize(tmp_path, config, ["geoff3d"], ["prior", "sequential"]) == 0
    rows = list(__import__("csv").DictReader((tmp_path / "results.csv").open()))
    assert all(float(r["Peak_GiB"]) == 2.0 for r in rows)
    assert all(r["status"] == "complete" for r in rows)
    state_path = tmp_path / "geoff3d_sequential/test/scene/run_state.json"
    state = json.loads(state_path.read_text())
    state["protocol"]["post_chunk_align_mode"] = "sim3"
    state_path.write_text(json.dumps(state))
    assert summarize(tmp_path, config, ["geoff3d"], ["prior", "sequential"]) == 1
    assert "incomparable" in (tmp_path / "results.md").read_text()
