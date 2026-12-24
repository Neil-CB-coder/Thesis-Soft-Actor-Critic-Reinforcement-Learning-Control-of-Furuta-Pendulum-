"""Profile V13 arm damping and actuator lag on development calibration data.

This is a diagnostic only.  It keeps every other parameter from the frozen
V13 memory-fit candidate and evaluates a small damping/lag grid on the same
actuator-memory identification records used by that fit.  It does not read or
use the reserved validation trial.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from v13_model_fit import fit_v13_model as base
from v13_model_refinement import fit_v13_memory as memory


FIT_ROOT = (
    ROOT
    / "v13_model_refinement"
    / "results"
    / "memory_fit_20261115_143432"
)
OUTPUT = HERE / "results" / "damping_lag_fit_profile.csv"


def normalized_cost(trials: list[base.Trial], predictions: list[np.ndarray]) -> float:
    residuals: list[np.ndarray] = []
    for trial, predicted in zip(trials, predictions):
        scale = np.maximum(
            np.ptp(np.column_stack((trial.theta, trial.alpha)), axis=0),
            math.radians(5.0),
        )
        error = (
            predicted[:, 1:3] - np.column_stack((trial.theta, trial.alpha))
        ) / scale
        residuals.append((error * np.asarray([1.5, 1.0]) / math.sqrt(len(trial.time))).ravel())
    vector = np.concatenate(residuals)
    return float(0.5 * np.dot(vector, vector))


def main() -> None:
    parameters = json.loads((FIT_ROOT / "parameters.json").read_text(encoding="utf-8"))
    paths = memory.load_identification_paths(base.DEFAULT_ARCHIVE)
    trials = [base.load_trial(path).downsample(step=3) for path in paths]
    simulator = memory.MemorySimulator(FIT_ROOT / "candidate.xml", integration_dt_s=0.002)

    v8_damping = 0.03768622945940115
    fitted_damping = float(parameters["b_theta"])
    damping_values = [0.0246, v8_damping, 0.0470, fitted_damping]
    lag_values = [0.002, 0.018, 0.036, 0.054, float(parameters["actuator_time_constant_s"])]

    rows: list[dict[str, float]] = []
    for damping in damping_values:
        for lag in lag_values:
            candidate = dict(parameters)
            candidate["b_theta"] = damping
            candidate["actuator_time_constant_s"] = lag
            predictions = [simulator.run(trial, candidate) for trial in trials]
            theta_errors = []
            alpha_errors = []
            for trial, predicted in zip(trials, predictions):
                theta_errors.append(math.degrees(float(np.sqrt(np.mean((predicted[:, 1] - trial.theta) ** 2)))))
                alpha_errors.append(math.degrees(float(np.sqrt(np.mean((predicted[:, 2] - trial.alpha) ** 2)))))
            row = {
                "b_theta": damping,
                "actuator_time_constant_s": lag,
                "normalized_cost": normalized_cost(trials, predictions),
                "mean_theta_rmse_deg": float(np.mean(theta_errors)),
                "mean_alpha_rmse_deg": float(np.mean(alpha_errors)),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
