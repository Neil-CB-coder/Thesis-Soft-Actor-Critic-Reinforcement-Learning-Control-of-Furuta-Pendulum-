"""Report baseline and fitted MuJoCo errors for every high-speed trial."""

import json
from pathlib import Path

import numpy as np

import analyze_high_speed as fit


ROOT = Path(__file__).resolve().parent


def metrics(measured, scales):
    times, predicted = fit.simulate(measured, scales)
    target = np.column_stack([
        np.interp(times, measured[:, 0], measured[:, column])
        for column in range(1, 5)
    ])
    difference = predicted - target
    difference[:, 1] = np.arctan2(
        np.sin(difference[:, 1]), np.cos(difference[:, 1])
    )
    error_deg = np.rad2deg(difference)
    return {
        "theta_rmse_deg": float(np.sqrt(np.mean(error_deg[:, 0] ** 2))),
        "alpha_rmse_deg": float(np.sqrt(np.mean(error_deg[:, 1] ** 2))),
        "theta_dot_rmse_deg_s": float(np.sqrt(np.mean(error_deg[:, 2] ** 2))),
        "alpha_dot_rmse_deg_s": float(np.sqrt(np.mean(error_deg[:, 3] ** 2))),
        "measured_max_abs_theta_deg": float(np.max(np.abs(np.rad2deg(target[:, 0])))),
        "predicted_max_abs_theta_deg": float(np.max(np.abs(np.rad2deg(predicted[:, 0])))),
        "measured_peak_abs_theta_dot_deg_s": float(np.max(np.abs(np.rad2deg(target[:, 2])))),
        "predicted_peak_abs_theta_dot_deg_s": float(np.max(np.abs(np.rad2deg(predicted[:, 2])))),
        "measured_peak_abs_alpha_dot_deg_s": float(np.max(np.abs(np.rad2deg(target[:, 3])))),
        "predicted_peak_abs_alpha_dot_deg_s": float(np.max(np.abs(np.rad2deg(predicted[:, 3])))),
    }


def main():
    result = json.loads((ROOT / "high_speed_fit_result.json").read_text(encoding="utf-8"))
    fitted = {
        "motor_torque": result["motor_torque_scale"],
        "theta_damping": result["theta_damping_scale"],
        "alpha_damping": result["alpha_damping_scale"],
        "theta_stiffness": 1.0,
    }
    baseline = {
        "motor_torque": 1.0,
        "theta_damping": 1.0,
        "alpha_damping": 1.0,
        "theta_stiffness": 1.0,
    }
    report = {"baseline": baseline, "fitted": fitted, "trials": {}}
    for path, measured in fit.load_trials():
        name = path.parent.name.split("_")[0]
        report["trials"][name] = {
            "baseline": metrics(measured, baseline),
            "fitted": metrics(measured, fitted),
        }
    (ROOT / "high_speed_fit_diagnostics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
