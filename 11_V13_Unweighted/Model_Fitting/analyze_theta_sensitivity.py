"""Inspect whether theta damping/friction can remove passive-arm mismatch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import fit_v13_model as fit


def metrics(trial: fit.Trial, predicted: np.ndarray) -> tuple[float, float, float]:
    theta_rmse = np.degrees(np.sqrt(np.mean((predicted[:, 1] - trial.theta) ** 2)))
    alpha_rmse = np.degrees(np.sqrt(np.mean((predicted[:, 2] - trial.alpha) ** 2)))
    theta_excursion = np.degrees(np.ptp(predicted[:, 1]))
    return float(theta_rmse), float(alpha_rmse), float(theta_excursion)


def main() -> None:
    result = Path(__file__).parent / "results" / "fit_20261114_130825"
    parameters = json.loads((result / "parameters.json").read_text(encoding="utf-8"))
    log_root = fit.DEFAULT_ARCHIVE / fit.LOG_ROOT_REL
    passive = fit.trim_passive_to_release(
        fit.load_trial(log_root / fit.PASSIVE_RELATIVE[4])
    )
    powered = fit.load_trial(
        log_root / "Calibration_Trials/p100/p100_20261113_133540/trial.csv"
    )
    simulator = fit.Simulator(fit.HERE / "base_model.xml")
    print("b_theta,friction,passive_theta_rmse,passive_alpha_rmse,passive_theta_excursion,p100_theta_rmse,p100_alpha_rmse")
    for b_theta in (0.02, 0.05, 0.10, 0.20):
        for friction in (0.00015, 0.0005, 0.0010, 0.0020, 0.0040):
            candidate = dict(parameters)
            candidate["b_theta"] = b_theta
            candidate["theta_frictionloss"] = friction
            passive_prediction = simulator.run(passive, candidate, parameters["post_telemetry_delay_steps"])
            powered_prediction = simulator.run(powered, candidate, parameters["post_telemetry_delay_steps"])
            pm = metrics(passive, passive_prediction)
            am = metrics(powered, powered_prediction)
            print(
                f"{b_theta},{friction},{pm[0]},{pm[1]},{pm[2]},{am[0]},{am[1]}"
            )


if __name__ == "__main__":
    main()
