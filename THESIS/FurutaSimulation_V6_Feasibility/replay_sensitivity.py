"""Replay optimized action sequences across one-at-a-time model scales."""

import csv
import json
from pathlib import Path

import numpy as np

from optimize_feasibility import RESULTS, make_env, rollout


CASES = [
    (
        "alpha_damping",
        "alpha_damping_050_summary.json",
        np.linspace(0.50, 1.00, 11),
    ),
    (
        "motor_torque",
        "baseline_frozen_refined_summary.json",
        np.linspace(1.00, 1.50, 11),
    ),
    (
        "theta_damping",
        "baseline_frozen_refined_summary.json",
        np.linspace(0.50, 1.00, 11),
    ),
    (
        "theta_stiffness",
        "baseline_frozen_refined_summary.json",
        np.linspace(0.00, 1.00, 6),
    ),
]


def main():
    rows = []
    for parameter, filename, values in CASES:
        payload = json.loads((RESULTS / filename).read_text(encoding="utf-8"))
        actions = np.asarray(payload["actions"], dtype=np.float64)
        for value in values:
            scales = {
                "theta_damping": 1.0,
                "alpha_damping": 1.0,
                "theta_stiffness": 1.0,
                "motor_torque": 1.0,
            }
            scales[parameter] = float(value)
            env = make_env(8.0, scales)
            result = rollout(env, actions, 25)
            env.close()
            result.pop("trace")
            row = {
                "parameter": parameter,
                "scale": float(value),
                "source_actions": filename,
                **result,
            }
            rows.append(row)
            print(
                f"{parameter}={value:.2f} "
                f"closest={result['closest_approach_deg']:.3f}deg "
                f"max_theta={result['max_abs_theta_deg']:.3f}deg "
                f"reached={result['reached_upright']}",
                flush=True,
            )

    path = RESULTS / "one_at_a_time_replay_sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
