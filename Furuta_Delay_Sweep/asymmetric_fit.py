"""Fit and holdout-test separate positive and negative Furuta drive gains."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import delay_sweep as common


ROOT = Path(__file__).resolve().parent


class AsymmetricSimulator:
    def __init__(self, xml=None):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml or ROOT / "model_asymmetric.xml"))
        self.data = mujoco.MjData(self.model)
        model = self.model
        self.theta_qpos = int(model.joint("theta").qposadr[0])
        self.alpha_qpos = int(model.joint("alpha").qposadr[0])
        self.theta_dof = int(model.joint("theta").dofadr[0])
        self.alpha_dof = int(model.joint("alpha").dofadr[0])
        self.positive_motor = model.actuator("arm_motor_positive").id
        self.negative_motor = model.actuator("arm_motor_negative").id
        if model.neq:
            raise ValueError("Coupled model must not contain joint locks")

    def run(self, rows, positive_gain, negative_gain, theta_damping, alpha_damping):
        model, data = self.model, self.data
        model.dof_damping[self.theta_dof] = theta_damping
        model.dof_damping[self.alpha_dof] = alpha_damping
        model.actuator_gear[self.positive_motor, 0] = positive_gain
        model.actuator_gear[self.negative_motor, 0] = negative_gain
        self.mj.mj_resetData(model, data)
        data.qpos[self.theta_qpos] = rows[0, 1]
        data.qpos[self.alpha_qpos] = np.pi - rows[0, 2]
        count = min(5, len(rows))
        data.qvel[self.theta_dof] = np.polyfit(rows[:count, 0], rows[:count, 1], 1)[0]
        data.qvel[self.alpha_dof] = -np.polyfit(rows[:count, 0], rows[:count, 2], 1)[0]
        self.mj.mj_forward(model, data)

        output = np.zeros_like(rows)
        output[:, 0] = rows[:, 0]
        output[:, 5] = rows[:, 5]
        for index, target in enumerate(rows[:, 0]):
            if index:
                command = rows[index - 1, 5]
                data.ctrl[self.positive_motor] = max(command, 0.0)
                data.ctrl[self.negative_motor] = min(command, 0.0)
                while target - data.time > 1e-10:
                    model.opt.timestep = min(0.002, target - data.time)
                    self.mj.mj_step(model, data)
            output[index, 1] = data.qpos[self.theta_qpos]
            output[index, 2] = np.pi - data.qpos[self.alpha_qpos]
        model.opt.timestep = 0.002
        output[:, 3] = common.velocities(rows[:, 0], output[:, 1])
        output[:, 4] = common.velocities(rows[:, 0], output[:, 2])
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite simulation")
        return output


def simulate(simulator, rows, parameters):
    return simulator.run(
        rows,
        parameters["K_tau_positive"],
        parameters["K_tau_negative"],
        parameters["b_theta"],
        parameters["b_alpha"],
    )


def fit(paths):
    from scipy.optimize import least_squares

    paths = [path.resolve() for path in paths]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("Provide at least two identification trials without duplicate paths")
    rows = [common.load(path) for path in paths]
    simulator = AsymmetricSimulator()
    alpha_damping = common.config()["b_alpha"]
    scales = [np.maximum(np.ptp(row[:, 1:3], axis=0), np.deg2rad(5)) for row in rows]

    def residual(log_parameters):
        positive_gain, negative_gain, theta_damping = np.exp(log_parameters)
        errors = []
        for row, scale in zip(rows, scales):
            predicted = simulator.run(
                row, positive_gain, negative_gain, theta_damping, alpha_damping
            )
            errors.append(
                ((predicted[:, 1:3] - row[:, 1:3]) / scale / np.sqrt(len(row))).ravel()
            )
        return np.concatenate(errors)

    candidates = []
    for initial in ((0.2, 0.25, 0.03), (0.3, 0.35, 0.08), (0.5, 0.6, 0.3)):
        result = least_squares(
            residual,
            np.log(initial),
            bounds=(np.log([0.0001, 0.0001, 0.000001]), np.log([2, 2, 2])),
            diff_step=0.001,
            max_nfev=120,
        )
        candidates.append(result)
        print("Search", initial, "cost", result.cost, "success", result.success, flush=True)

    best = min(candidates, key=lambda candidate: candidate.cost)
    positive_gain, negative_gain, theta_damping = np.exp(best.x)
    parameters = {
        "K_tau_positive": float(positive_gain),
        "K_tau_negative": float(negative_gain),
        "negative_to_positive_gain_ratio": float(negative_gain / positive_gain),
        "b_theta": float(theta_damping),
        "b_alpha": alpha_damping,
        "converged": bool(best.success),
        "cost": float(best.cost),
        "jacobian_condition": float(np.linalg.cond(best.jac)),
        "at_search_boundary": bool(np.any(best.active_mask)),
        "fit_files": [str(path) for path in paths],
        "fit_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
        "model_status": "CANDIDATE, not validated",
        "searches": [
            {
                "parameters": np.exp(candidate.x).tolist(),
                "cost": float(candidate.cost),
                "success": bool(candidate.success),
            }
            for candidate in candidates
        ],
    }
    destination = ROOT / "results" / datetime.now().strftime("asymmetric_fit_%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True)
    (destination / "parameters.json").write_text(json.dumps(parameters, indent=2))

    tree = ET.parse(ROOT / "model_asymmetric.xml")
    tree.find('.//joint[@name="theta"]').set("damping", str(theta_damping))
    tree.find('.//joint[@name="alpha"]').set("damping", str(alpha_damping))
    tree.find('.//motor[@name="arm_motor_positive"]').set("gear", str(positive_gain))
    tree.find('.//motor[@name="arm_motor_negative"]').set("gear", str(negative_gain))
    tree.find("compiler").set("meshdir", "../../meshes")
    tree.write(destination / "candidate.xml", encoding="unicode")
    for index, row in enumerate(rows, 1):
        common.report(destination, f"identification{index}", row, simulate(simulator, row, parameters))
    print("Candidate saved:", destination)


def validate(parameter_path, trial_path):
    parameters = json.loads(parameter_path.read_text())
    trial_digest = hashlib.sha256(trial_path.read_bytes()).hexdigest()
    if trial_digest in parameters["fit_sha256"]:
        raise ValueError("This trial was used for fitting; supply a held-out trial")
    rows = common.load(trial_path)
    destination = parameter_path.parent / datetime.now().strftime("validation_%Y%m%d_%H%M%S_%f")
    destination.mkdir()
    simulator = AsymmetricSimulator(parameter_path.parent / "candidate.xml")
    common.report(destination, "holdout", rows, simulate(simulator, rows, parameters))
    print("Holdout results:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit_parser = subparsers.add_parser("fit")
    fit_parser.add_argument("trials", nargs="+", type=Path)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("parameters", type=Path)
    validate_parser.add_argument("trial", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "fit":
        fit(arguments.trials)
    else:
        validate(arguments.parameters, arguments.trial)


if __name__ == "__main__":
    main()
