"""Fit a V13 actuator refinement with separate powered and idle friction."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v13_model_fit import fit_v13_model as base


DEFAULT_ARCHIVE = base.DEFAULT_ARCHIVE
PREVIOUS_VALIDATION = Path(
    r"C:\Users\Neil Christian\Documents\Thesis 2026\Furuta Technical Archive"
    r"\11_V13_Unweighted\Hardware_Logs\Validation\validation_20261115_121917"
)
PREVIOUS_FIT = HERE.parent / "v13_model_fit" / "results" / "fit_20261114_130825"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def time_window(trial: base.Trial, end_s: float) -> base.Trial:
    keep = trial.time <= end_s
    return base.Trial(
        path=trial.path,
        name=trial.name,
        time=trial.time[keep],
        theta=trial.theta[keep],
        alpha=trial.alpha[keep],
        theta_dot=trial.theta_dot[keep],
        alpha_dot=trial.alpha_dot[keep],
        pwm=trial.pwm[keep],
    )


class RefinedSimulator(base.Simulator):
    """MuJoCo plant with command-state-dependent theta friction."""

    def run(self, trial: base.Trial, parameters: dict[str, float], delay_steps: int) -> np.ndarray:
        model = self.model
        model.dof_damping[self.theta_dof] = parameters["b_theta"]
        model.dof_damping[self.alpha_dof] = parameters["b_alpha"]
        model.jnt_stiffness[model.joint("theta").id] = parameters["theta_stiffness"]
        model.dof_frictionloss[self.alpha_dof] = parameters["alpha_frictionloss"]
        model.actuator_gear[self.positive_motor, 0] = parameters["K_tau_positive"]
        model.actuator_gear[self.negative_motor, 0] = parameters["K_tau_negative"]

        data = self.mj.MjData(model)
        data.qpos[self.theta_qpos] = trial.theta[0]
        data.qpos[self.alpha_qpos] = np.pi - trial.alpha[0]
        if trial.name.startswith("passive_"):
            data.qvel[self.theta_dof] = 0.0
            data.qvel[self.alpha_dof] = 0.0
        else:
            count = min(8, len(trial.time))
            data.qvel[self.theta_dof] = np.polyfit(trial.time[:count], trial.theta[:count], 1)[0]
            data.qvel[self.alpha_dof] = -np.polyfit(trial.time[:count], trial.alpha[:count], 1)[0]
        self.mj.mj_forward(model, data)

        mapped = self.map_pwm(
            trial.pwm,
            parameters["positive_deadzone_pwm"],
            parameters["negative_deadzone_pwm"],
        )
        output = np.zeros((len(trial.time), 5), dtype=np.float64)
        output[:, 0] = trial.time
        for index, target in enumerate(trial.time):
            if index:
                command_index = max(0, index - 1 - delay_steps)
                command = mapped[command_index]
                powered = abs(command) > 1e-12
                model.dof_frictionloss[self.theta_dof] = (
                    parameters["theta_frictionloss_powered"]
                    if powered else parameters["theta_frictionloss_idle"]
                )
                data.ctrl[self.positive_motor] = max(command, 0.0)
                data.ctrl[self.negative_motor] = min(command, 0.0)
                while target - data.time > 1e-10:
                    model.opt.timestep = min(0.002, target - data.time)
                    self.mj.mj_step(model, data)
            output[index, 1] = data.qpos[self.theta_qpos]
            output[index, 2] = np.pi - data.qpos[self.alpha_qpos]
        model.opt.timestep = 0.002
        output[:, 3] = base.causal_velocity(trial.time, output[:, 1])
        output[:, 4] = base.causal_velocity(trial.time, output[:, 2])
        if not np.isfinite(output).all():
            raise ValueError(f"nonfinite simulation for {trial.name}")
        return output


def passive_parameters(b_alpha: float, alpha_friction: float) -> dict[str, float]:
    return {
        "K_tau_positive": 0.20,
        "K_tau_negative": 0.25,
        "b_theta": 0.047,
        "b_alpha": b_alpha,
        "positive_deadzone_pwm": 59.0,
        "negative_deadzone_pwm": 65.0,
        "theta_stiffness": 0.006,
        "theta_frictionloss_powered": 0.001,
        "theta_frictionloss_idle": 0.006,
        "alpha_frictionloss": alpha_friction,
    }


def fit_passive_alpha(
    simulator: RefinedSimulator, trials: list[base.Trial]
) -> tuple[float, float, dict]:
    from scipy.optimize import least_squares

    working = [time_window(trial, 4.0).downsample() for trial in trials]

    def residual(log_values: np.ndarray) -> np.ndarray:
        b_alpha, alpha_friction = np.exp(log_values)
        parameters = passive_parameters(float(b_alpha), float(alpha_friction))
        errors = []
        for trial in working:
            predicted = simulator.run(trial, parameters, delay_steps=0)
            scale = max(float(np.ptp(trial.alpha)), math.radians(10.0))
            errors.append((predicted[:, 2] - trial.alpha) / scale / math.sqrt(len(trial.time)))
        return np.concatenate(errors)

    initials = ((0.0015, 0.0001), (0.0030, 0.0005), (0.0008, 0.0010))
    searches = []
    for initial in initials:
        result = least_squares(
            residual,
            np.log(initial),
            bounds=(np.log([1e-5, 1e-6]), np.log([0.05, 0.01])),
            diff_step=0.002,
            max_nfev=120,
        )
        searches.append(result)
        print("passive alpha search", initial, "cost", result.cost, flush=True)
    best = min(searches, key=lambda item: item.cost)
    b_alpha, alpha_friction = np.exp(best.x)
    return float(b_alpha), float(alpha_friction), {
        "cost": float(best.cost),
        "converged": bool(best.success),
        "at_search_boundary": bool(np.any(best.active_mask)),
        "searches": [
            {
                "initial": list(initial),
                "b_alpha": float(np.exp(result.x[0])),
                "alpha_frictionloss": float(np.exp(result.x[1])),
                "cost": float(result.cost),
                "success": bool(result.success),
            }
            for initial, result in zip(initials, searches)
        ],
    }


def unpack_active(
    log_values: np.ndarray,
    b_alpha: float,
    alpha_friction: float,
    deadzones: dict[str, float],
) -> dict[str, float]:
    kp, kn, b_theta, stiffness, powered_friction, idle_extra = np.exp(log_values)
    return {
        "K_tau_positive": float(kp),
        "K_tau_negative": float(kn),
        "b_theta": float(b_theta),
        "b_alpha": float(b_alpha),
        "positive_deadzone_pwm": float(deadzones["positive_deadzone_pwm"]),
        "negative_deadzone_pwm": float(deadzones["negative_deadzone_pwm"]),
        "theta_stiffness": float(stiffness),
        "theta_frictionloss_powered": float(powered_friction),
        "theta_frictionloss_idle": float(powered_friction + idle_extra),
        "alpha_frictionloss": float(alpha_friction),
    }


def fit_candidate(
    simulator: RefinedSimulator,
    active_trials: list[base.Trial],
    passive_trials: list[base.Trial],
    b_alpha: float,
    alpha_friction: float,
    deadzones: dict[str, float],
    delay_steps: int,
) -> tuple[dict[str, float], dict]:
    from scipy.optimize import least_squares

    working = [trial.downsample() for trial in active_trials]
    working += [time_window(trial, 4.0).downsample() for trial in passive_trials]
    scales = [
        np.maximum(
            np.ptp(np.column_stack((trial.theta, trial.alpha)), axis=0),
            math.radians(5.0),
        )
        for trial in working
    ]

    def residual(log_values: np.ndarray) -> np.ndarray:
        parameters = unpack_active(log_values, b_alpha, alpha_friction, deadzones)
        errors = []
        for trial, scale in zip(working, scales):
            predicted = simulator.run(trial, parameters, delay_steps)
            angle_error = (
                predicted[:, 1:3] - np.column_stack((trial.theta, trial.alpha))
            ) / scale
            errors.append((angle_error / math.sqrt(len(trial.time))).ravel())
        return np.concatenate(errors)

    initials = (
        (0.20, 0.25, 0.03, 0.004, 0.0005, 0.004),
        (0.35, 0.40, 0.06, 0.012, 0.0015, 0.008),
        (0.12, 0.16, 0.015, 0.002, 0.0002, 0.002),
    )
    lower = np.log([0.05, 0.05, 0.001, 0.0001, 0.00001, 0.00001])
    upper = np.log([1.20, 1.20, 0.50, 0.10, 0.02, 0.05])
    searches = []
    for initial in initials:
        result = least_squares(
            residual,
            np.log(initial),
            bounds=(lower, upper),
            diff_step=0.002,
            max_nfev=150,
        )
        searches.append(result)
        print("refined delay", delay_steps, "search", initial, "cost", result.cost, flush=True)
    best = min(searches, key=lambda item: item.cost)
    return unpack_active(best.x, b_alpha, alpha_friction, deadzones), {
        "delay_steps": delay_steps,
        "cost": float(best.cost),
        "converged": bool(best.success),
        "jacobian_condition": float(np.linalg.cond(best.jac)),
        "at_search_boundary": bool(np.any(best.active_mask)),
        "searches": [
            {
                "initial": list(initial),
                "raw_parameters": np.exp(result.x).tolist(),
                "cost": float(result.cost),
                "success": bool(result.success),
            }
            for initial, result in zip(initials, searches)
        ],
    }


def write_candidate_xml(source: Path, destination: Path, parameters: dict[str, float]) -> None:
    tree = ET.parse(source)
    theta = tree.find('.//joint[@name="theta"]')
    alpha = tree.find('.//joint[@name="alpha"]')
    positive = tree.find('.//motor[@name="arm_motor_positive"]')
    negative = tree.find('.//motor[@name="arm_motor_negative"]')
    if any(item is None for item in (theta, alpha, positive, negative)):
        raise ValueError("base model is missing required joints or actuators")
    theta.set("damping", str(parameters["b_theta"]))
    theta.set("stiffness", str(parameters["theta_stiffness"]))
    theta.set("frictionloss", str(parameters["theta_frictionloss_idle"]))
    alpha.set("damping", str(parameters["b_alpha"]))
    alpha.set("frictionloss", str(parameters["alpha_frictionloss"]))
    positive.set("gear", str(parameters["K_tau_positive"]))
    negative.set("gear", str(parameters["K_tau_negative"]))
    compiler = tree.find("compiler")
    if compiler is None:
        raise ValueError("base model is missing compiler settings")
    compiler.set("meshdir", "../../meshes")
    tree.write(destination, encoding="unicode")


def build_manifest(log_root: Path, passive_paths: list[Path], active_paths: list[Path]) -> dict:
    manifest = base.build_manifest(log_root, passive_paths, active_paths)
    old_trial = PREVIOUS_VALIDATION / "trial.csv"
    old_metadata = PREVIOUS_VALIDATION / "metadata.json"
    reserved = HERE / "reserved_validation_v2.json"
    manifest["model_revision_provenance"] = {
        "previous_validation_influenced_structure_choice": True,
        "previous_validation_used_in_numerical_fit": False,
        "previous_validation_trial": str(old_trial.resolve()),
        "previous_validation_trial_sha256": sha256(old_trial),
        "previous_validation_metadata_sha256": sha256(old_metadata),
        "reserved_validation_v2": str(reserved.resolve()),
        "reserved_validation_v2_sha256": sha256(reserved),
        "rule": "The previous validation cannot validate this revision; validation_v2 remains unseen until the revised fit is frozen.",
    }
    return manifest


def fit(archive_root: Path, output_root: Path) -> Path:
    log_root = archive_root / base.LOG_ROOT_REL
    passive_paths = [log_root / relative for relative in base.PASSIVE_RELATIVE]
    active_paths = [log_root / relative for relative in base.ACTIVE_RELATIVE]
    missing = [path for path in passive_paths + active_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required fitting data:\n" + "\n".join(map(str, missing)))
    passive = [base.trim_passive_to_release(base.load_trial(path)) for path in passive_paths]
    active = [base.load_trial(path) for path in active_paths]

    stamp = datetime.now().strftime("refined_fit_%Y%m%d_%H%M%S")
    destination = output_root / stamp
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "plots").mkdir()
    (destination / "simulations").mkdir()

    manifest = build_manifest(log_root, passive_paths, active_paths)
    (destination / "accepted_data_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    simulator = RefinedSimulator(HERE / "base_model.xml")
    b_alpha, alpha_friction, passive_details = fit_passive_alpha(simulator, passive)
    print("selected passive parameters", b_alpha, alpha_friction, flush=True)
    deadzones = base.estimate_deadzones(active)
    print("deadzone estimates", deadzones, flush=True)

    candidates = []
    for delay_steps in (0, 1, 2):
        parameters, details = fit_candidate(
            simulator, active, passive, b_alpha, alpha_friction, deadzones, delay_steps
        )
        candidates.append({"parameters": parameters, "details": details})
    selected = min(candidates, key=lambda item: item["details"]["cost"])
    parameters = dict(selected["parameters"])
    parameters.update({
        "post_telemetry_delay_steps": int(selected["details"]["delay_steps"]),
        "control_hz": 100,
        "model_status": "REFINED DEVELOPMENT CANDIDATE; validation_v2 remains unseen",
        "passive_alpha_fit": passive_details,
        "deadzone_fit": deadzones,
        "delay_candidate_comparison": [item["details"] for item in candidates],
    })
    (destination / "parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    runtime = {
        "implementation_required": True,
        "theta_friction_switch": {
            "powered_when": "absolute mapped action > 0",
            "powered_frictionloss": parameters["theta_frictionloss_powered"],
            "idle_frictionloss": parameters["theta_frictionloss_idle"],
        },
        "alpha_frictionloss": parameters["alpha_frictionloss"],
        "warning": "candidate.xml stores idle theta friction. The MuJoCo environment must switch to powered friction while a nonzero mapped action is applied.",
    }
    (destination / "runtime_actuator.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    write_candidate_xml(HERE / "base_model.xml", destination / "candidate.xml", parameters)
    shutil.copy2(HERE / "base_model.xml", destination / "base_model.xml")
    shutil.copy2(HERE / "reserved_validation_v2.json", destination / "reserved_validation_v2.json")

    fitted = RefinedSimulator(destination / "candidate.xml")
    reports = []
    for role, trials in (("passive_damping", passive), ("powered_dynamics", active)):
        for trial in trials:
            predicted = fitted.run(trial, parameters, parameters["post_telemetry_delay_steps"])
            metrics = base.save_trial_report(destination / "simulations", trial, predicted)
            plot = destination / "simulations" / f"{trial.name}_angles.png"
            plot.replace(destination / "plots" / plot.name)
            reports.append({"role": role, "trial": trial.name, "file": str(trial.path), **metrics})
    (destination / "all_trial_rmse.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")

    active_reports = [item for item in reports if item["role"] == "powered_dynamics"]
    passive_reports = [item for item in reports if item["role"] == "passive_damping"]
    old_summary = json.loads((PREVIOUS_FIT / "fit_summary.json").read_text(encoding="utf-8"))
    metrics = ("theta_rmse_deg", "alpha_rmse_deg", "theta_dot_rmse_deg_s", "alpha_dot_rmse_deg_s")
    mean_active = {key: float(np.mean([item[key] for item in active_reports])) for key in metrics}
    mean_passive = {key: float(np.mean([item[key] for item in passive_reports])) for key in metrics}
    summary = {
        "status": "development comparison only; validation_v2 not collected",
        "selected_delay_steps": parameters["post_telemetry_delay_steps"],
        "selected_cost": selected["details"]["cost"],
        "parameters": {key: parameters[key] for key in (
            "K_tau_positive", "K_tau_negative", "b_theta", "b_alpha",
            "positive_deadzone_pwm", "negative_deadzone_pwm", "theta_stiffness",
            "theta_frictionloss_powered", "theta_frictionloss_idle", "alpha_frictionloss",
        )},
        "mean_powered_rmse": mean_active,
        "mean_passive_rmse": mean_passive,
        "previous_development_candidate": {
            "name": PREVIOUS_FIT.name,
            "mean_powered_rmse": old_summary["mean_powered_rmse"],
            "mean_passive_rmse": old_summary["mean_passive_rmse"],
        },
    }
    (destination / "fit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (destination / "FIT_STATUS.md").write_text(
        "# V13 refined development candidate\n\n"
        "This model uses only development calibration records. The previous held-out trial was not used in the numerical fit, but its failure motivated the model structure; it cannot validate this revision.\n\n"
        f"- powered theta RMSE: {mean_active['theta_rmse_deg']:.3f} deg\n"
        f"- powered alpha RMSE: {mean_active['alpha_rmse_deg']:.3f} deg\n"
        f"- passive theta RMSE: {mean_passive['theta_rmse_deg']:.3f} deg\n"
        f"- passive alpha RMSE: {mean_passive['alpha_rmse_deg']:.3f} deg\n"
        f"- powered theta friction: {parameters['theta_frictionloss_powered']:.8f}\n"
        f"- idle theta friction: {parameters['theta_frictionloss_idle']:.8f}\n"
        f"- alpha friction: {parameters['alpha_frictionloss']:.8f}\n\n"
        "Next step: review development residuals, freeze or reject this structure, then and only then deploy the reserved validation_v2 profile.\n",
        encoding="utf-8",
    )
    print("V13 refined development fit saved:", destination, flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    arguments = parser.parse_args()
    fit(arguments.archive_root.resolve(), arguments.output_root.resolve())


if __name__ == "__main__":
    main()
