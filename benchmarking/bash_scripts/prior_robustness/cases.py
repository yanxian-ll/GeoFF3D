"""Fixed, reviewable robustness conditions; all magnitudes are in metres/degrees."""

CASES = {
    "baseline": {},
    "clean": {"translation_std": [0.0, 0.0, 0.0], "rotation_std_deg": [0.0, 0.0, 0.0]},
    "roll_pitch_1deg": {
        "rotation_std_deg": [1.0, 1.0, 1.0],
        "rotation_clip_deg": [3.0, 3.0, 3.0],
    },
    "roll_pitch_3deg": {
        "rotation_std_deg": [3.0, 3.0, 1.0],
        "rotation_clip_deg": [9.0, 9.0, 3.0],
    },
    "roll_pitch_5deg": {
        "rotation_std_deg": [5.0, 5.0, 1.0],
        "rotation_clip_deg": [15.0, 15.0, 3.0],
    },
    "translation_bias": {"translation_bias": [1.0, 1.0, 2.0]},
    "rotation_bias": {"rotation_bias_deg": [2.0, 2.0, 3.0]},
    "correlated_rp3": {
        "rotation_std_deg": [3.0, 3.0, 1.0],
        "rotation_clip_deg": [9.0, 9.0, 3.0],
        "correlation": 0.95,
    },
    "linear_drift": {
        "translation_drift_end": [2.0, 2.0, 3.0],
        "rotation_drift_end_deg": [3.0, 3.0, 3.0],
    },
    **{
        f"missing_rotation_{percent}": {"missing_rotation": percent / 100.0}
        for percent in (25, 50, 75)
    },
    **{
        f"missing_pose_{percent}": {
            "missing_translation": percent / 100.0,
            "missing_rotation": percent / 100.0,
        }
        for percent in (25, 50, 75)
    },
}


def reference_case(case):
    return "roll_pitch_3deg" if case == "correlated_rp3" else "baseline"


def expand_cases(selected):
    ordered = []

    def add(case):
        if case not in CASES:
            raise ValueError(f"Unknown robustness case: {case}")
        if case != "baseline":
            add(reference_case(case))
        if case not in ordered:
            ordered.append(case)

    for case in selected:
        add(case)
    return ordered


def corruption_config(defaults, case):
    return {**defaults, "enabled": True, **CASES[case]}
