"""Recompute cumulative balance time for a defensible ±30 degree arm band."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    results = []
    for steps_path in ROOT.glob("training_runs/v20*/**/*_steps.csv"):
        summary_path = steps_path.with_name(
            steps_path.name.replace("_steps.csv", "_summary.json")
        )
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("initialization_mode") != "downward":
            continue
        episode_stable = defaultdict(int)
        episode_count = defaultdict(int)
        with steps_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                episode = int(row["episode"])
                episode_count[episode] += 1
                stable = (
                    abs(float(row["alpha_error_deg"])) <= 10.0
                    and abs(np.rad2deg(float(row["alpha_dot_rad_s"]))) <= 20.0
                    and abs(float(row["theta_deg"])) <= 30.0
                    and abs(np.rad2deg(float(row["theta_dot_rad_s"]))) <= 45.0
                )
                episode_stable[episode] += int(stable)
        if not episode_count:
            continue
        # All current V20 screens use 10 ms control except the explicitly
        # labelled control-interval experiment.
        frame_skip = 5
        if "control_interval_screen" in str(steps_path):
            label = summary.get("label", "")
            if label.startswith("frame_skip_"):
                frame_skip = int(label.rsplit("_", 1)[1])
        dt = 0.002 * frame_skip
        balance_times = [episode_stable[key] * dt for key in episode_count]
        results.append(
            {
                "path": str(summary_path.relative_to(ROOT)),
                "label": summary.get("label"),
                "episodes": len(balance_times),
                "swing_up_success_rate_pct": summary["swing_up_success_rate_pct"],
                "capture_loss_count_mean": summary["capture_loss_count_mean"],
                "balance_time_30deg_mean_s": float(np.mean(balance_times)),
                "balance_time_15deg_reported_s": summary["balance_time_mean_s"],
                "jitter_pwm_rms": summary["near_upright_pwm_delta_rms"],
                "theta_guard_rate_pct": summary["theta_guard_episode_rate_pct"],
            }
        )
    eligible = [
        row for row in results
        if row["swing_up_success_rate_pct"] == 100.0
        and row["capture_loss_count_mean"] == 0.0
        and row["theta_guard_rate_pct"] == 0.0
    ]
    eligible.sort(
        key=lambda row: (
            row["balance_time_30deg_mean_s"],
            -row["jitter_pwm_rms"],
        ),
        reverse=True,
    )
    output = ROOT / "training_runs/v20_center_band_analysis_20261121.json"
    output.write_text(json.dumps(eligible, indent=2), encoding="utf-8")
    for row in eligible[:30]:
        print(
            f"balance30={row['balance_time_30deg_mean_s']:.3f}s "
            f"jitter={row['jitter_pwm_rms']:.3f} "
            f"n={row['episodes']} {row['path']}"
        )


if __name__ == "__main__":
    main()
