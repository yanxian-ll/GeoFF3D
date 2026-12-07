#!/usr/bin/env python3
"""Summarize dense N-view baseline model results as Markdown tables."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

MODEL_ORDER = ("vggt", "pi3", "vggt-ft", "pi3-ft", "geoff3d")
DEFAULT_ALIGNMENT = {model: "sim3" for model in MODEL_ORDER}
DEFAULT_ALIGNMENT["geoff3d"] = "sim3_yaw"
DEFAULT_VIEWS = (8, 16, 24, 32)
METRICS = (
    ("Rel-Depth↓", "relative_depth_mae"),
    ("Ray↓", "ray_angle_mean_deg"),
    ("CD↓", "chamfer_l1_m"),
    ("ATE-S↓", "ate_rmse_m_s"),
    ("ATE-I↓", "ate_rmse_m"),
    ("Rot↓", "rotation_mae_deg"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("experiments/model_benchmarking"),
    )
    parser.add_argument("--views", type=int, nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument(
        "--alignment-method",
        choices=("none", "sim3", "sim3_yaw"),
        default=None,
        help="Override the per-model defaults and use one alignment for all models.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--precision", type=int, default=4)
    return parser.parse_args()


def load_results(
    root: Path, views: list[int], alignment_method: str | None
) -> dict[int, dict[str, dict]]:
    results = {}
    for num_views in views:
        by_model = {}
        base = root / f"dense_{num_views}_view"
        for model in MODEL_ORDER:
            model_alignment = alignment_method or DEFAULT_ALIGNMENT[model]
            path = base / model / model_alignment / "results.json"
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict):
                by_model[model] = payload
        if by_model:
            results[num_views] = by_model
    return results


def dataset_order(results: dict[int, dict[str, dict]]) -> list[str]:
    names = {
        dataset
        for by_model in results.values()
        for payload in by_model.values()
        for dataset in payload
    }
    average_names = sorted(name for name in names if name.lower() == "average")
    return sorted(names - set(average_names)) + average_names


def number(payload: dict, dataset: str, metric: str) -> float:
    try:
        value = float(payload[dataset][metric])
    except (KeyError, TypeError, ValueError):
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def format_number(value: float, best: float, precision: int) -> str:
    if not math.isfinite(value):
        return "—"
    text = f"{value:.{precision}f}"
    if math.isfinite(best) and math.isclose(
        value, best, rel_tol=1e-9, abs_tol=1e-12
    ):
        return f"**{text}**"
    return text


def render_table(by_model: dict[str, dict], dataset: str, precision: int) -> list[str]:
    models = [model for model in MODEL_ORDER if model in by_model]
    best = {}
    for _label, metric in METRICS:
        values = [number(by_model[model], dataset, metric) for model in models]
        finite = [value for value in values if math.isfinite(value)]
        best[metric] = min(finite) if finite else float("nan")

    rows = []
    for model in models:
        cells = [
            format_number(
                number(by_model[model], dataset, metric), best[metric], precision
            )
            for _label, metric in METRICS
        ]
        rows.append([model, *cells])

    headers = ["Model", *(label for label, _metric in METRICS)]
    widths = [
        max(len(header), *(len(row[index]) for row in rows), 3)
        for index, header in enumerate(headers)
    ]

    def render_row(cells: list[str]) -> str:
        formatted = [cells[0].ljust(widths[0])]
        formatted.extend(
            cell.rjust(width) for cell, width in zip(cells[1:], widths[1:])
        )
        return "| " + " | ".join(formatted) + " |"

    separator = [":" + "-" * (widths[0] - 1)]
    separator.extend("-" * (width - 1) + ":" for width in widths[1:])
    return [
        render_row(headers),
        "| " + " | ".join(separator) + " |",
        *map(render_row, rows),
    ]


def main() -> int:
    args = parse_args()
    results = load_results(args.results_root, args.views, args.alignment_method)
    if not results:
        searched = ", ".join(f"dense_{views}_view" for views in args.views)
        raise FileNotFoundError(
            f"No baseline results.json found under {args.results_root} ({searched})"
        )

    alignment_label = args.alignment_method or "mixed_default"
    output = args.output or (args.results_root / f"model_baselines_{alignment_label}.md")
    lines = [
        "# Dense N-view model benchmark",
        "",
        (
            f"- Alignment: `{args.alignment_method}` for all models."
            if args.alignment_method
            else "- Alignment: `sim3_yaw` for GeoFF3D; `sim3` for all other models."
        ),
        "- ATE-S uses the Points alignment; ATE-I uses independent Pose alignment.",
        "- All columns are lower-is-better; the best available value is bold.",
        "- Missing result files or metrics are omitted/shown as `—`.",
        "",
    ]
    datasets = dataset_order(results)
    for num_views in args.views:
        if num_views not in results:
            continue
        lines.extend((f"## {num_views} views", ""))
        for dataset in datasets:
            if not any(dataset in payload for payload in results[num_views].values()):
                continue
            lines.extend((f"### {dataset}", ""))
            lines.extend(render_table(results[num_views], dataset, args.precision))
            lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote model benchmark summary: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
