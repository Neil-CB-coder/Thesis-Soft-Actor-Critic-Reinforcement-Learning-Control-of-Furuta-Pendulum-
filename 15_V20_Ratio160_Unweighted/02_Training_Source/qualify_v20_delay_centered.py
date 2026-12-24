"""Compare delay-centered V20 against its exact V18 baseline at ±30° theta."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "training_runs/v20_v18_delay_centered_10k_20261121/evaluations"


def balance_30(steps_path):
    stable = defaultdict(int)
    seen = set()
    with steps_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            episode = int(row["episode"])
            seen.add(episode)
            qualifies = (
                abs(float(row["alpha_error_deg"])) <= 10.0
                and abs(np.rad2deg(float(row["alpha_dot_rad_s"]))) <= 20.0
                and abs(float(row["theta_deg"])) <= 30.0
                and abs(np.rad2deg(float(row["theta_dot_rad_s"]))) <= 45.0
            )
            stable[episode] += int(qualifies)
    return float(np.mean([stable[episode] * 0.01 for episode in seen]))


def collect(step):
    rows = {}
    pattern = f"*step_{step:09d}_summary.json"
    for summary_path in RUN.glob(pattern):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        steps_path = summary_path.with_name(
            summary_path.name.replace("_summary.json", "_steps.csv")
        )
        mode = summary["initialization_mode"]
        rows[mode] = {
            "mode": mode,
            "swing_up_success_rate_pct": summary["swing_up_success_rate_pct"],
            "capture_loss_count_mean": summary["capture_loss_count_mean"],
            "theta_guard_episode_rate_pct": summary["theta_guard_episode_rate_pct"],
            "balance_time_30deg_mean_s": balance_30(steps_path),
            "jitter_pwm_rms": summary["near_upright_pwm_delta_rms"],
            "capture_duration_mean_s": summary["longest_capture_duration_mean_s"],
        }
    return rows


def main():
    baseline = collect(5000)
    candidate = collect(10000)
    comparison = []
    for mode in sorted(set(baseline) & set(candidate)):
        before = baseline[mode]
        after = candidate[mode]
        comparison.append(
            {
                "mode": mode,
                "baseline": before,
                "candidate": after,
                "balance_delta_s": (
                    after["balance_time_30deg_mean_s"]
                    - before["balance_time_30deg_mean_s"]
                ),
                "jitter_delta_pwm_rms": (
                    after["jitter_pwm_rms"] - before["jitter_pwm_rms"]
                ),
            }
        )
    downward = next(row for row in comparison if row["mode"] == "downward")
    safety_pass = all(
        row["candidate"]["swing_up_success_rate_pct"] == 100.0
        and row["candidate"]["theta_guard_episode_rate_pct"] == 0.0
        and row["candidate"]["capture_loss_count_mean"]
        <= row["baseline"]["capture_loss_count_mean"]
        for row in comparison
    )
    qualification = {
        "downward_balance_improved": downward["balance_delta_s"] > 0.0,
        "downward_jitter_improved": downward["jitter_delta_pwm_rms"] < 0.0,
        "downward_balance_at_least_8s": (
            downward["candidate"]["balance_time_30deg_mean_s"] >= 8.0
        ),
        "downward_jitter_at_most_8pwm": (
            downward["candidate"]["jitter_pwm_rms"] <= 8.0
        ),
        "all_modes_safety_and_capture_nonregression": safety_pass,
    }
    qualification["qualified"] = all(qualification.values())
    report = {"qualification": qualification, "comparison": comparison}
    output = ROOT / "training_runs/v20_delay_centered_qualification_20261121.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in comparison:
        print(
            f"{row['mode']}: balance30 "
            f"{row['baseline']['balance_time_30deg_mean_s']:.3f}->"
            f"{row['candidate']['balance_time_30deg_mean_s']:.3f}s, jitter "
            f"{row['baseline']['jitter_pwm_rms']:.3f}->"
            f"{row['candidate']['jitter_pwm_rms']:.3f}, losses "
            f"{row['baseline']['capture_loss_count_mean']:.2f}->"
            f"{row['candidate']['capture_loss_count_mean']:.2f}"
        )
    print(json.dumps(qualification, indent=2))


if __name__ == "__main__":
    main()
