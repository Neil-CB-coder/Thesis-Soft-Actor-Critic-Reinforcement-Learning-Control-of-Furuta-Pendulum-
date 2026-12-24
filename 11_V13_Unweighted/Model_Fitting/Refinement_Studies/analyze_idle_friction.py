"""Development-only sweep of idle theta friction for the refined structure."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import fit_v13_refined as refined


def main() -> None:
    result = Path(__file__).parent / "results" / "refined_fit_20261115_122902"
    parameters = json.loads((result / "parameters.json").read_text(encoding="utf-8"))
    log_root = refined.DEFAULT_ARCHIVE / refined.base.LOG_ROOT_REL
    passive = [
        refined.base.trim_passive_to_release(refined.base.load_trial(log_root / relative))
        for relative in refined.base.PASSIVE_RELATIVE
    ]
    active = [
        refined.base.load_trial(log_root / relative)
        for relative in refined.base.ACTIVE_RELATIVE
    ]
    objective_trials = [trial.downsample() for trial in active]
    objective_trials += [refined.time_window(trial, 4.0).downsample() for trial in passive]
    simulator = refined.RefinedSimulator(refined.HERE / "base_model.xml")

    print("idle_friction,normalized_cost,mean_powered_theta_rmse,mean_passive_theta_rmse")
    for idle_friction in (0.00013, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016):
        candidate = dict(parameters)
        candidate["theta_frictionloss_idle"] = idle_friction
        squared = []
        for trial in objective_trials:
            prediction = simulator.run(trial, candidate, parameters["post_telemetry_delay_steps"])
            scale = np.maximum(
                np.ptp(np.column_stack((trial.theta, trial.alpha)), axis=0),
                math.radians(5.0),
            )
            error = (
                prediction[:, 1:3] - np.column_stack((trial.theta, trial.alpha))
            ) / scale / math.sqrt(len(trial.time))
            squared.extend(error.ravel() ** 2)
        active_theta = []
        passive_theta = []
        for group, trials in ((active_theta, active), (passive_theta, passive)):
            for trial in trials:
                prediction = simulator.run(trial, candidate, parameters["post_telemetry_delay_steps"])
                group.append(refined.base.rmse_metrics(trial, prediction)["theta_rmse_deg"])
        print(
            f"{idle_friction},{0.5 * float(np.sum(squared))},"
            f"{float(np.mean(active_theta))},{float(np.mean(passive_theta))}"
        )


if __name__ == "__main__":
    main()
