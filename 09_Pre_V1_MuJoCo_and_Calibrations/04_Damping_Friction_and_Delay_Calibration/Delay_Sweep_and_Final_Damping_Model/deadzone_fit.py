"""Fit a direction-dependent PWM dead-zone map around the coupled MuJoCo model."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import asymmetric_fit
import delay_sweep as common


ROOT = Path(__file__).resolve().parent
BASE_XML = ROOT / "model_asymmetric.xml"


class DeadzoneSimulator:
    def __init__(self, xml=None):
        self.simulator = asymmetric_fit.AsymmetricSimulator(xml or BASE_XML)

    @staticmethod
    def map_input(rows, positive_deadzone_pwm, negative_deadzone_pwm):
        mapped = rows.copy()
        pwm = rows[:, 5] * 255.0
        effective = np.zeros_like(pwm)
        positive = pwm > positive_deadzone_pwm
        negative = pwm < -negative_deadzone_pwm
        effective[positive] = (pwm[positive] - positive_deadzone_pwm) / (255.0 - positive_deadzone_pwm)
        effective[negative] = (pwm[negative] + negative_deadzone_pwm) / (255.0 - negative_deadzone_pwm)
        mapped[:, 5] = effective
        return mapped

    def run(self, rows, parameters):
        mapped = self.map_input(
            rows,
            parameters["positive_deadzone_pwm"],
            parameters["negative_deadzone_pwm"],
        )
        predicted = self.simulator.run(
            mapped,
            parameters["K_tau_positive"],
            parameters["K_tau_negative"],
            parameters["b_theta"],
            parameters["b_alpha"],
        )
        predicted[:, 5] = rows[:, 5]
        return predicted


def fit(paths):
    from scipy.optimize import least_squares

    paths = [path.resolve() for path in paths]
    if len(paths) < 6 or len(set(paths)) != len(paths):
        raise ValueError("Provide at least six distinct development trials")
    full_rows = [common.load(path) for path in paths]
    # Fifty hertz retains pulse timing and coupled motion while keeping the
    # multi-trial nonlinear search practical.
    rows = [row[::2] for row in full_rows]
    scales = [np.maximum(np.ptp(row[:, 1:3], axis=0), np.deg2rad(5)) for row in rows]
    simulator = DeadzoneSimulator()
    alpha_damping = common.config()["b_alpha"]

    def unpack(log_parameters):
        positive_gain, negative_gain, theta_damping, positive_deadzone, negative_deadzone = np.exp(log_parameters)
        return {
            "K_tau_positive": positive_gain,
            "K_tau_negative": negative_gain,
            "b_theta": theta_damping,
            "b_alpha": alpha_damping,
            "positive_deadzone_pwm": positive_deadzone,
            "negative_deadzone_pwm": negative_deadzone,
        }

    def residual(log_parameters):
        parameters = unpack(log_parameters)
        errors = []
        for row, scale in zip(rows, scales):
            predicted = simulator.run(row, parameters)
            errors.append(
                ((predicted[:, 1:3] - row[:, 1:3]) / scale / np.sqrt(len(row))).ravel()
            )
        return np.concatenate(errors)

    bounds = (
        np.log([0.0001, 0.0001, 0.000001, 1.0, 1.0]),
        np.log([2.0, 2.0, 2.0, 100.0, 100.0]),
    )
    candidates = []
    for initial in (
        (0.45, 0.45, 0.06, 49.0, 59.0),
        (0.30, 0.40, 0.03, 35.0, 50.0),
        (0.80, 0.80, 0.20, 60.0, 65.0),
    ):
        result = least_squares(
            residual,
            np.log(initial),
            bounds=bounds,
            diff_step=0.001,
            max_nfev=150,
        )
        candidates.append(result)
        print("Search", initial, "cost", result.cost, "success", result.success, flush=True)

    best = min(candidates, key=lambda candidate: candidate.cost)
    parameters = {key: float(value) for key, value in unpack(best.x).items()}
    parameters.update(
        {
            "converged": bool(best.success),
            "cost": float(best.cost),
            "jacobian_condition": float(np.linalg.cond(best.jac)),
            "at_search_boundary": bool(np.any(best.active_mask)),
            "model_status": "DEVELOPMENT MODEL; no unused validation trial",
            "fit_files": [str(path) for path in paths],
            "fit_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
            "searches": [
                {
                    "parameters": np.exp(candidate.x).tolist(),
                    "cost": float(candidate.cost),
                    "success": bool(candidate.success),
                }
                for candidate in candidates
            ],
        }
    )
    destination = ROOT / "results" / datetime.now().strftime("deadzone_fit_%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True)
    (destination / "parameters.json").write_text(json.dumps(parameters, indent=2))
    (destination / "actuator_map.json").write_text(
        json.dumps(
            {
                "input": "normalized PWM command",
                "positive": "max((255*u-positive_deadzone_pwm)/(255-positive_deadzone_pwm), 0)",
                "negative": "min((255*u+negative_deadzone_pwm)/(255-negative_deadzone_pwm), 0)",
                "parameters": {
                    key: parameters[key]
                    for key in (
                        "positive_deadzone_pwm",
                        "negative_deadzone_pwm",
                        "K_tau_positive",
                        "K_tau_negative",
                    )
                },
            },
            indent=2,
        )
    )

    import xml.etree.ElementTree as ET

    tree = ET.parse(BASE_XML)
    tree.find('.//joint[@name="theta"]').set("damping", str(parameters["b_theta"]))
    tree.find('.//joint[@name="alpha"]').set("damping", str(parameters["b_alpha"]))
    tree.find('.//motor[@name="arm_motor_positive"]').set("gear", str(parameters["K_tau_positive"]))
    tree.find('.//motor[@name="arm_motor_negative"]').set("gear", str(parameters["K_tau_negative"]))
    tree.find("compiler").set("meshdir", "../../meshes")
    tree.write(destination / "candidate.xml", encoding="unicode")

    rmse_report = []
    for index, (path, row) in enumerate(zip(paths, full_rows), 1):
        predicted = DeadzoneSimulator(destination / "candidate.xml").run(row, parameters)
        errors = np.rad2deg(np.sqrt(np.mean((row[:, 1:5] - predicted[:, 1:5]) ** 2, axis=0)))
        name = f"development{index}"
        common.report(destination, name, row, predicted)
        rmse_report.append(
            {
                "name": name,
                "file": str(path),
                "theta_rmse_deg": float(errors[0]),
                "alpha_rmse_deg": float(errors[1]),
                "theta_dot_rmse_deg_s": float(errors[2]),
                "alpha_dot_rmse_deg_s": float(errors[3]),
            }
        )
    (destination / "all_trial_rmse.json").write_text(json.dumps(rmse_report, indent=2))
    print("Dead-zone development candidate saved:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    arguments = parser.parse_args()
    fit(arguments.trials)


if __name__ == "__main__":
    main()
