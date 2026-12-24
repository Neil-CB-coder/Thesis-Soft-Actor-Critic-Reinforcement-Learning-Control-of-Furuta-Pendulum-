"""Fit a V13 theta Stribeck-friction refinement on development data only."""

from __future__ import annotations

import argparse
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
import fit_v13_refined as refined


IDLE_REFINEMENT = HERE / "results" / "refined_fit_20261115_122902"
ORIGINAL_FIT = HERE.parent / "v13_model_fit" / "results" / "fit_20261114_130825"


class StribeckSimulator(base.Simulator):
    """MuJoCo plant with velocity-dependent theta friction loss."""

    def run(self, trial: base.Trial, parameters: dict[str, float], delay_steps: int = 0) -> np.ndarray:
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
        dynamic_friction = parameters["theta_frictionloss_dynamic"]
        static_friction = parameters["theta_frictionloss_static"]
        transition_speed = parameters["theta_stribeck_velocity_rad_s"]
        output = np.zeros((len(trial.time), 5), dtype=np.float64)
        output[:, 0] = trial.time
        for index, target in enumerate(trial.time):
            if index:
                command_index = max(0, index - 1 - delay_steps)
                command = mapped[command_index]
                data.ctrl[self.positive_motor] = max(command, 0.0)
                data.ctrl[self.negative_motor] = min(command, 0.0)
                while target - data.time > 1e-10:
                    speed = abs(float(data.qvel[self.theta_dof]))
                    blend = math.exp(-((speed / transition_speed) ** 2))
                    model.dof_frictionloss[self.theta_dof] = (
                        dynamic_friction + (static_friction - dynamic_friction) * blend
                    )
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


def unpack(
    log_values: np.ndarray,
    transition_speed: float,
    b_alpha: float,
    alpha_friction: float,
    deadzones: dict[str, float],
) -> dict[str, float]:
    kp, kn, b_theta, stiffness, dynamic_friction, static_extra = np.exp(log_values)
    return {
        "K_tau_positive": float(kp),
        "K_tau_negative": float(kn),
        "b_theta": float(b_theta),
        "b_alpha": float(b_alpha),
        "positive_deadzone_pwm": float(deadzones["positive_deadzone_pwm"]),
        "negative_deadzone_pwm": float(deadzones["negative_deadzone_pwm"]),
        "theta_stiffness": float(stiffness),
        "theta_frictionloss_dynamic": float(dynamic_friction),
        "theta_frictionloss_static": float(dynamic_friction + static_extra),
        "theta_stribeck_velocity_rad_s": float(transition_speed),
        "alpha_frictionloss": float(alpha_friction),
    }


def fit_candidate(
    simulator: StribeckSimulator,
    active: list[base.Trial],
    passive: list[base.Trial],
    transition_speed: float,
    b_alpha: float,
    alpha_friction: float,
    deadzones: dict[str, float],
) -> tuple[dict[str, float], dict]:
    from scipy.optimize import least_squares

    working = [trial.downsample() for trial in active]
    working += [refined.time_window(trial, 4.0).downsample() for trial in passive]
    scales = [
        np.maximum(np.ptp(np.column_stack((trial.theta, trial.alpha)), axis=0), math.radians(5.0))
        for trial in working
    ]

    def residual(log_values: np.ndarray) -> np.ndarray:
        parameters = unpack(log_values, transition_speed, b_alpha, alpha_friction, deadzones)
        errors = []
        for trial, scale in zip(working, scales):
            predicted = simulator.run(trial, parameters, delay_steps=0)
            angle_error = (
                predicted[:, 1:3] - np.column_stack((trial.theta, trial.alpha))
            ) / scale
            errors.append((angle_error / math.sqrt(len(trial.time))).ravel())
        return np.concatenate(errors)

    initials = (
        (0.18, 0.23, 0.025, 0.003, 0.0003, 0.003),
        (0.32, 0.38, 0.05, 0.010, 0.0010, 0.008),
        (0.12, 0.16, 0.015, 0.0015, 0.0001, 0.001),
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
            max_nfev=160,
        )
        searches.append(result)
        print("Stribeck speed", transition_speed, "search", initial, "cost", result.cost, flush=True)
    best = min(searches, key=lambda item: item.cost)
    return unpack(best.x, transition_speed, b_alpha, alpha_friction, deadzones), {
        "transition_speed_rad_s": transition_speed,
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
    theta.set("frictionloss", str(parameters["theta_frictionloss_static"]))
    alpha.set("damping", str(parameters["b_alpha"]))
    alpha.set("frictionloss", str(parameters["alpha_frictionloss"]))
    positive.set("gear", str(parameters["K_tau_positive"]))
    negative.set("gear", str(parameters["K_tau_negative"]))
    compiler = tree.find("compiler")
    if compiler is None:
        raise ValueError("base model is missing compiler settings")
    compiler.set("meshdir", "../../meshes")
    tree.write(destination, encoding="unicode")


def fit(output_root: Path) -> Path:
    log_root = base.DEFAULT_ARCHIVE / base.LOG_ROOT_REL
    passive_paths = [log_root / relative for relative in base.PASSIVE_RELATIVE]
    active_paths = [log_root / relative for relative in base.ACTIVE_RELATIVE]
    passive = [base.trim_passive_to_release(base.load_trial(path)) for path in passive_paths]
    active = [base.load_trial(path) for path in active_paths]
    idle_parameters = json.loads((IDLE_REFINEMENT / "parameters.json").read_text(encoding="utf-8"))
    b_alpha = float(idle_parameters["b_alpha"])
    alpha_friction = float(idle_parameters["alpha_frictionloss"])
    deadzones = base.estimate_deadzones(active)

    stamp = datetime.now().strftime("stribeck_fit_%Y%m%d_%H%M%S")
    destination = output_root / stamp
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "plots").mkdir()
    (destination / "simulations").mkdir()
    manifest = refined.build_manifest(log_root, passive_paths, active_paths)
    manifest["refinement"] = {
        "type": "velocity-dependent Stribeck theta friction",
        "delay_steps_fixed": 0,
        "delay_reason": "Applied-PWM telemetry is the simulation input and the preceding refined comparison favored zero added delay.",
    }
    (destination / "accepted_data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    simulator = StribeckSimulator(HERE / "base_model.xml")
    candidates = []
    for transition_speed in (0.03, 0.10, 0.30):
        parameters, details = fit_candidate(
            simulator, active, passive, transition_speed, b_alpha, alpha_friction, deadzones
        )
        candidates.append({"parameters": parameters, "details": details})
    selected = min(candidates, key=lambda item: item["details"]["cost"])
    parameters = dict(selected["parameters"])
    parameters.update({
        "post_telemetry_delay_steps": 0,
        "control_hz": 100,
        "model_status": "STRIBECK DEVELOPMENT CANDIDATE; validation_v2 remains unseen",
        "transition_speed_comparison": [item["details"] for item in candidates],
        "deadzone_fit": deadzones,
    })
    (destination / "parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    runtime = {
        "implementation_required": True,
        "theta_friction_formula": "dynamic + (static - dynamic) * exp(-(abs(theta_dot) / transition_velocity)^2)",
        "theta_frictionloss_dynamic": parameters["theta_frictionloss_dynamic"],
        "theta_frictionloss_static": parameters["theta_frictionloss_static"],
        "theta_stribeck_velocity_rad_s": parameters["theta_stribeck_velocity_rad_s"],
        "warning": "candidate.xml stores static friction. The environment must update theta frictionloss at each MuJoCo substep using this formula.",
    }
    (destination / "runtime_actuator.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    write_candidate_xml(HERE / "base_model.xml", destination / "candidate.xml", parameters)
    shutil.copy2(HERE / "base_model.xml", destination / "base_model.xml")
    shutil.copy2(HERE / "reserved_validation_v2.json", destination / "reserved_validation_v2.json")

    fitted = StribeckSimulator(destination / "candidate.xml")
    reports = []
    for role, trials in (("passive_damping", passive), ("powered_dynamics", active)):
        for trial in trials:
            prediction = fitted.run(trial, parameters, delay_steps=0)
            metrics = base.save_trial_report(destination / "simulations", trial, prediction)
            plot = destination / "simulations" / f"{trial.name}_angles.png"
            plot.replace(destination / "plots" / plot.name)
            reports.append({"role": role, "trial": trial.name, "file": str(trial.path), **metrics})
    (destination / "all_trial_rmse.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")

    metric_names = ("theta_rmse_deg", "alpha_rmse_deg", "theta_dot_rmse_deg_s", "alpha_dot_rmse_deg_s")
    active_reports = [item for item in reports if item["role"] == "powered_dynamics"]
    passive_reports = [item for item in reports if item["role"] == "passive_damping"]
    mean_active = {key: float(np.mean([item[key] for item in active_reports])) for key in metric_names}
    mean_passive = {key: float(np.mean([item[key] for item in passive_reports])) for key in metric_names}
    original = json.loads((ORIGINAL_FIT / "fit_summary.json").read_text(encoding="utf-8"))
    idle = json.loads((IDLE_REFINEMENT / "fit_summary.json").read_text(encoding="utf-8"))
    summary = {
        "status": "development comparison only; validation_v2 not collected",
        "selected_cost": selected["details"]["cost"],
        "parameters": {key: parameters[key] for key in (
            "K_tau_positive", "K_tau_negative", "b_theta", "b_alpha",
            "theta_stiffness", "theta_frictionloss_dynamic", "theta_frictionloss_static",
            "theta_stribeck_velocity_rad_s", "alpha_frictionloss",
        )},
        "mean_powered_rmse": mean_active,
        "mean_passive_rmse": mean_passive,
        "comparison": {
            "original_candidate": {
                "mean_powered_rmse": original["mean_powered_rmse"],
                "mean_passive_rmse": original["mean_passive_rmse"],
            },
            "rejected_idle_refinement": {
                "mean_powered_rmse": idle["mean_powered_rmse"],
                "mean_passive_rmse": idle["mean_passive_rmse"],
            },
        },
    }
    (destination / "fit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (destination / "FIT_STATUS.md").write_text(
        "# V13 Stribeck development candidate\n\n"
        "Development data only. The previous validation was excluded from the numerical fit and validation_v2 remains unseen.\n\n"
        f"- powered theta RMSE: {mean_active['theta_rmse_deg']:.3f} deg\n"
        f"- powered alpha RMSE: {mean_active['alpha_rmse_deg']:.3f} deg\n"
        f"- passive theta RMSE: {mean_passive['theta_rmse_deg']:.3f} deg\n"
        f"- passive alpha RMSE: {mean_passive['alpha_rmse_deg']:.3f} deg\n"
        f"- dynamic theta friction: {parameters['theta_frictionloss_dynamic']:.8f}\n"
        f"- static theta friction: {parameters['theta_frictionloss_static']:.8f}\n"
        f"- transition velocity: {parameters['theta_stribeck_velocity_rad_s']:.3f} rad/s\n\n"
        "Review development residuals and identifiability before deciding whether to freeze this candidate.\n",
        encoding="utf-8",
    )
    print("V13 Stribeck development fit saved:", destination, flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    arguments = parser.parse_args()
    fit(arguments.output_root.resolve())


if __name__ == "__main__":
    main()
