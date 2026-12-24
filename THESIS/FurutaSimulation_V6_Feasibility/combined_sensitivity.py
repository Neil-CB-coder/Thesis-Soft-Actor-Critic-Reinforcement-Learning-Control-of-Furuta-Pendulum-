"""Small combined motor-torque/arm-damping sensitivity grid."""

import csv
import json

import numpy as np

from optimize_feasibility import RESULTS, make_env, rollout


def main():
    source = RESULTS / "baseline_frozen_refined_summary.json"
    actions = np.asarray(
        json.loads(source.read_text(encoding="utf-8"))["actions"], dtype=float
    )
    rows = []
    for theta_damping in (0.85, 0.90, 0.95, 1.00):
        for motor_torque in (1.00, 1.025, 1.05, 1.075, 1.10):
            scales = {
                "theta_damping": theta_damping,
                "alpha_damping": 1.0,
                "theta_stiffness": 1.0,
                "motor_torque": motor_torque,
            }
            env = make_env(8.0, scales)
            result = rollout(env, actions, 25)
            env.close()
            result.pop("trace")
            row = {**scales, **result}
            rows.append(row)
            print(
                f"b_theta={theta_damping:.3f} torque={motor_torque:.3f} "
                f"closest={result['closest_approach_deg']:.3f}deg "
                f"max_theta={result['max_abs_theta_deg']:.3f}deg "
                f"reached={result['reached_upright']}"
            )
    with (RESULTS / "combined_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
