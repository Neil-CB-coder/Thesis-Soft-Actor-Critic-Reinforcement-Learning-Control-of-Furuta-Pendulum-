"""Fit theta restoring stiffness and friction with measured PWM dead zones."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import deadzone_fit
import delay_sweep as common


ROOT = Path(__file__).resolve().parent
POSITIVE_DEADZONE_PWM = 48.8
NEGATIVE_DEADZONE_PWM = 58.66


class SpringFrictionSimulator(deadzone_fit.DeadzoneSimulator):
    def run(self, rows, parameters):
        model = self.simulator.model
        theta_joint = model.joint("theta").id
        model.jnt_stiffness[theta_joint] = parameters["theta_stiffness"]
        model.dof_frictionloss[self.simulator.theta_dof] = parameters["theta_frictionloss"]
        return super().run(rows, parameters)


def fit(paths):
    from scipy.optimize import least_squares

    paths = [path.resolve() for path in paths]
    if len(paths) < 6 or len(set(paths)) != len(paths):
        raise ValueError("Provide at least six distinct development trials")
    full_rows = [common.load(path) for path in paths]
    rows = [row[::2] for row in full_rows]
    scales = [np.maximum(np.ptp(row[:, 1:3], axis=0), np.deg2rad(5)) for row in rows]
    simulator = SpringFrictionSimulator()
    alpha_damping = common.config()["b_alpha"]

    def unpack(log_parameters):
        positive_gain, negative_gain, theta_damping, theta_stiffness, theta_frictionloss = np.exp(log_parameters)
        return {
            "K_tau_positive": positive_gain,
            "K_tau_negative": negative_gain,
            "b_theta": theta_damping,
            "b_alpha": alpha_damping,
            "positive_deadzone_pwm": POSITIVE_DEADZONE_PWM,
            "negative_deadzone_pwm": NEGATIVE_DEADZONE_PWM,
            "theta_stiffness": theta_stiffness,
            "theta_frictionloss": theta_frictionloss,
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
        np.log([0.0001, 0.0001, 0.000001, 0.000001, 0.000001]),
        np.log([2.0, 2.0, 2.0, 1.0, 0.2]),
    )
    candidates = []
    for initial in (
        (0.40, 0.50, 0.08, 0.01, 0.005),
        (0.45, 0.55, 0.05, 0.03, 0.01),
        (0.80, 0.80, 0.20, 0.10, 0.03),
    ):
        result = least_squares(
            residual,
            np.log(initial),
            bounds=bounds,
            diff_step=0.002,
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
            "deadzone_source": "fixed from seven-trial single-pulse amplitude sweep",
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
    destination = ROOT / "results" / datetime.now().strftime("spring_friction_fit_%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True)
    (destination / "parameters.json").write_text(json.dumps(parameters, indent=2))
    (destination / "actuator_map.json").write_text(
        json.dumps(
            {
                "positive_deadzone_pwm": POSITIVE_DEADZONE_PWM,
                "negative_deadzone_pwm": NEGATIVE_DEADZONE_PWM,
                "mapping_implemented_by": "companion simulation/controller code before MuJoCo actuators",
            },
            indent=2,
        )
    )

    tree = ET.parse(ROOT / "model_asymmetric.xml")
    theta = tree.find('.//joint[@name="theta"]')
    theta.set("damping", str(parameters["b_theta"]))
    theta.set("stiffness", str(parameters["theta_stiffness"]))
    theta.set("frictionloss", str(parameters["theta_frictionloss"]))
    tree.find('.//joint[@name="alpha"]').set("damping", str(parameters["b_alpha"]))
    tree.find('.//motor[@name="arm_motor_positive"]').set("gear", str(parameters["K_tau_positive"]))
    tree.find('.//motor[@name="arm_motor_negative"]').set("gear", str(parameters["K_tau_negative"]))
    tree.find("compiler").set("meshdir", "../../meshes")
    tree.write(destination / "candidate.xml", encoding="unicode")

    rmse_report = []
    for index, (path, row) in enumerate(zip(paths, full_rows), 1):
        predicted = SpringFrictionSimulator(destination / "candidate.xml").run(row, parameters)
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
    print("Spring-friction development candidate saved:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    arguments = parser.parse_args()
    fit(arguments.trials)


if __name__ == "__main__":
    main()
