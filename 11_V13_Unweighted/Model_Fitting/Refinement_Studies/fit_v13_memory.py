"""Fit the V13 plant with stiction and first-order actuator memory.

This fitter uses development calibration records only.  The reserved V2
validation profile must remain unrun until a candidate has been reviewed and
frozen.
"""

from __future__ import annotations

import argparse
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
IDENTIFICATION_RELATIVE = Path(
    "11_V13_Unweighted/Hysteresis_Identification/Hardware_Logs"
)
PREVIOUS_VALIDATION = Path(
    r"C:\Users\Neil Christian\Documents\Thesis 2026\Furuta Technical Archive"
    r"\11_V13_Unweighted\Hardware_Logs\Validation\validation_20261115_121917"
)
PASSIVE_ALPHA_SOURCE = (
    HERE / "results" / "refined_fit_20261115_122902" / "parameters.json"
)
EXPECTED_PROFILES = (
    "coast_pos",
    "coast_neg",
    "memory_pos",
    "memory_neg",
    "breakaway_pos",
    "breakaway_neg",
)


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


def load_identification_paths(archive_root: Path) -> list[Path]:
    root = archive_root / IDENTIFICATION_RELATIVE
    paths: list[Path] = []
    for profile in EXPECTED_PROFILES:
        matches = sorted(root.glob(f"{profile}_*/trial.csv"))
        if len(matches) != 2:
            raise ValueError(
                f"expected exactly two {profile} trials under {root}, found {len(matches)}"
            )
        paths.extend(matches)
    return paths


def estimate_breakaway_deadzones(trials: list[base.Trial]) -> dict[str, object]:
    """Extrapolate zero motion from the three within-run pulse responses."""
    points: dict[str, list[tuple[float, float]]] = {"positive": [], "negative": []}
    segments = ((55.0, 0.75, 0.95), (65.0, 1.45, 1.65), (75.0, 2.15, 2.35))
    for trial in trials:
        if trial.name.startswith("breakaway_pos_"):
            direction = "positive"
        elif trial.name.startswith("breakaway_neg_"):
            direction = "negative"
        else:
            continue
        for magnitude, start_s, end_s in segments:
            start = int(np.argmin(np.abs(trial.time - start_s)))
            end = int(np.argmin(np.abs(trial.time - end_s)))
            movement = abs(math.degrees(trial.theta[end] - trial.theta[start]))
            points[direction].append((magnitude, movement))

    output: dict[str, object] = {}
    for direction, values in points.items():
        if len(values) != 6:
            raise ValueError(f"expected six {direction} breakaway points, found {len(values)}")
        x = np.asarray([item[0] for item in values])
        y = np.asarray([item[1] for item in values])
        slope, intercept = np.polyfit(x, y, 1)
        deadzone = float(np.clip(-intercept / slope, 1.0, 54.0))
        predicted = slope * x + intercept
        ss_res = float(np.sum((y - predicted) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        output[f"{direction}_deadzone_pwm"] = deadzone
        output[f"{direction}_slope_deg_per_pwm"] = float(slope)
        output[f"{direction}_r_squared"] = 1.0 - ss_res / ss_tot if ss_tot else 1.0
        output[f"{direction}_points"] = [[float(a), float(b)] for a, b in values]
    return output


class MemorySimulator(base.Simulator):
    """MuJoCo plant with Stribeck stiction and a filtered motor command."""

    def __init__(self, xml_path: Path, integration_dt_s: float = 0.002):
        super().__init__(xml_path)
        self.integration_dt_s = float(integration_dt_s)

    def run(self, trial: base.Trial, parameters: dict[str, float], delay_steps: int = 0) -> np.ndarray:
        model = self.model
        model.dof_damping[self.theta_dof] = parameters["b_theta"]
        model.dof_damping[self.alpha_dof] = parameters["b_alpha"]
        model.jnt_stiffness[model.joint("theta").id] = 0.0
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
        time_constant = parameters["actuator_time_constant_s"]
        motor_state = 0.0
        output = np.zeros((len(trial.time), 5), dtype=np.float64)
        output[:, 0] = trial.time

        for index, target in enumerate(trial.time):
            if index:
                command_index = max(0, index - 1 - delay_steps)
                command = mapped[command_index]
                while target - data.time > 1e-10:
                    dt = min(self.integration_dt_s, target - data.time)
                    motor_state += (1.0 - math.exp(-dt / time_constant)) * (command - motor_state)
                    speed = abs(float(data.qvel[self.theta_dof]))
                    blend = math.exp(-((speed / transition_speed) ** 2))
                    model.dof_frictionloss[self.theta_dof] = (
                        dynamic_friction + (static_friction - dynamic_friction) * blend
                    )
                    data.ctrl[self.positive_motor] = max(motor_state, 0.0)
                    data.ctrl[self.negative_motor] = min(motor_state, 0.0)
                    model.opt.timestep = dt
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
    deadzones: dict[str, object],
) -> dict[str, float]:
    kp, kn, b_theta, dynamic_friction, static_extra, time_constant = np.exp(log_values)
    return {
        "K_tau_positive": float(kp),
        "K_tau_negative": float(kn),
        "b_theta": float(b_theta),
        "b_alpha": float(b_alpha),
        "positive_deadzone_pwm": float(deadzones["positive_deadzone_pwm"]),
        "negative_deadzone_pwm": float(deadzones["negative_deadzone_pwm"]),
        "theta_stiffness": 0.0,
        "theta_frictionloss_dynamic": float(dynamic_friction),
        "theta_frictionloss_static": float(dynamic_friction + static_extra),
        "theta_stribeck_velocity_rad_s": float(transition_speed),
        "actuator_time_constant_s": float(time_constant),
        "alpha_frictionloss": float(alpha_friction),
    }


def fit_candidate(
    simulator: MemorySimulator,
    identification: list[base.Trial],
    transition_speed: float,
    b_alpha: float,
    alpha_friction: float,
    deadzones: dict[str, object],
    initials: tuple[tuple[float, ...], ...],
    max_nfev: int,
) -> tuple[dict[str, float], dict]:
    from scipy.optimize import least_squares

    # The new mixed-pulse records identify the newly introduced actuator
    # state.  Legacy powered and passive records are kept as independent
    # development checks rather than diluting this targeted objective.
    working = [trial.downsample(step=3) for trial in identification]
    scales = [
        np.maximum(
            np.ptp(np.column_stack((trial.theta, trial.alpha)), axis=0),
            math.radians(5.0),
        )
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
            component_weight = np.asarray([1.5, 1.0])
            errors.append((angle_error * component_weight / math.sqrt(len(trial.time))).ravel())
        return np.concatenate(errors)

    lower = np.log([0.03, 0.03, 0.0005, 0.000001, 0.000001, 0.002])
    upper = np.log([1.50, 1.50, 0.50, 0.03, 0.15, 0.30])
    searches = []
    for initial in initials:
        result = least_squares(
            residual,
            np.log(initial),
            bounds=(lower, upper),
            diff_step=0.002,
            max_nfev=max_nfev,
        )
        searches.append(result)
        print(
            "memory fit transition",
            transition_speed,
            "initial",
            initial,
            "cost",
            result.cost,
            "success",
            result.success,
            flush=True,
        )
    best = min(searches, key=lambda item: item.cost)
    return unpack(best.x, transition_speed, b_alpha, alpha_friction, deadzones), {
        "transition_speed_rad_s": transition_speed,
        "cost": float(best.cost),
        "converged": bool(best.success),
        "at_search_boundary": bool(np.any(best.active_mask)),
        "jacobian_condition": float(np.linalg.cond(best.jac)),
        "searches": [
            {
                "initial": list(initial),
                "parameters": np.exp(result.x).tolist(),
                "cost": float(result.cost),
                "success": bool(result.success),
                "active_mask": result.active_mask.tolist(),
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
    theta.set("stiffness", "0")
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


def mean_metrics(reports: list[dict[str, object]]) -> dict[str, float]:
    keys = (
        "theta_rmse_deg",
        "alpha_rmse_deg",
        "theta_dot_rmse_deg_s",
        "alpha_dot_rmse_deg_s",
    )
    return {key: float(np.mean([float(item[key]) for item in reports])) for key in keys}


def build_manifest(
    passive_paths: list[Path],
    old_active_paths: list[Path],
    identification_paths: list[Path],
) -> dict[str, object]:
    accepted = []
    for role, used_in_fit, paths in (
        ("passive_damping_verification", False, passive_paths),
        ("legacy_powered_verification", False, old_active_paths),
        ("actuator_memory_identification", True, identification_paths),
    ):
        for path in paths:
            accepted.append(
                {
                    "role": role,
                    "used_in_numerical_fit": used_in_fit,
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                }
            )
    old_trial = PREVIOUS_VALIDATION / "trial.csv"
    old_metadata = PREVIOUS_VALIDATION / "metadata.json"
    reserved = HERE / "reserved_validation_v2.json"
    return {
        "status": "development data only; reserved validation_v2 remains unrun",
        "accepted": accepted,
        "excluded_from_numerical_fit": [
            {
                "role": "previous_failed_validation",
                "path": str(old_trial.resolve()),
                "sha256": sha256(old_trial),
                "reason": "influenced structure choice but cannot validate this revision",
            },
            {
                "role": "previous_failed_validation_metadata",
                "path": str(old_metadata.resolve()),
                "sha256": sha256(old_metadata),
                "reason": "provenance only",
            },
        ],
        "reserved_validation_v2": {
            "path": str(reserved.resolve()),
            "sha256": sha256(reserved),
            "used_in_fit": False,
            "run_allowed": False,
        },
    }


def fit(archive_root: Path, output_root: Path) -> Path:
    log_root = archive_root / base.LOG_ROOT_REL
    passive_paths = [log_root / relative for relative in base.PASSIVE_RELATIVE]
    old_active_paths = [log_root / relative for relative in base.ACTIVE_RELATIVE]
    identification_paths = load_identification_paths(archive_root)
    missing = [path for path in passive_paths + old_active_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing fitting data:\n" + "\n".join(map(str, missing)))

    passive = [base.trim_passive_to_release(base.load_trial(path)) for path in passive_paths]
    old_active = [base.load_trial(path) for path in old_active_paths]
    identification = [base.load_trial(path) for path in identification_paths]
    alpha_source = json.loads(PASSIVE_ALPHA_SOURCE.read_text(encoding="utf-8"))
    b_alpha = float(alpha_source["b_alpha"])
    alpha_friction = float(alpha_source["alpha_frictionloss"])
    deadzones = estimate_breakaway_deadzones(identification)

    stamp = datetime.now().strftime("memory_fit_%Y%m%d_%H%M%S")
    destination = output_root / stamp
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "simulations").mkdir()
    (destination / "plots").mkdir()
    manifest = build_manifest(passive_paths, old_active_paths, identification_paths)
    (destination / "accepted_data_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (destination / "breakaway_estimate.json").write_text(
        json.dumps(deadzones, indent=2), encoding="utf-8"
    )

    # Four-millisecond integration is used only during optimization.  Final
    # reports and the intended runtime use the original two-millisecond step.
    simulator = MemorySimulator(HERE / "base_model.xml", integration_dt_s=0.004)
    coarse_initial = ((0.28, 0.32, 0.035, 0.0005, 0.012, 0.040),)
    coarse = []
    for transition_speed in (0.03, 0.10):
        parameters, details = fit_candidate(
            simulator,
            identification,
            transition_speed,
            b_alpha,
            alpha_friction,
            deadzones,
            coarse_initial,
            max_nfev=35,
        )
        coarse.append({"parameters": parameters, "details": details})
    selected_transition = min(coarse, key=lambda item: item["details"]["cost"])[
        "details"
    ]["transition_speed_rad_s"]

    coarse_best = min(coarse, key=lambda item: item["details"]["cost"])["parameters"]
    final_initials = (
        (
            coarse_best["K_tau_positive"],
            coarse_best["K_tau_negative"],
            coarse_best["b_theta"],
            coarse_best["theta_frictionloss_dynamic"],
            coarse_best["theta_frictionloss_static"] - coarse_best["theta_frictionloss_dynamic"],
            coarse_best["actuator_time_constant_s"],
        ),
        (0.18, 0.22, 0.018, 0.0015, 0.025, 0.090),
    )
    parameters, details = fit_candidate(
        simulator,
        identification,
        selected_transition,
        b_alpha,
        alpha_friction,
        deadzones,
        final_initials,
        max_nfev=70,
    )
    parameters.update(
        {
            "post_telemetry_delay_steps": 0,
            "control_hz": 100,
            "optimization_integration_dt_s": 0.004,
            "runtime_integration_dt_s": 0.002,
            "model_status": "DEVELOPMENT CANDIDATE; reserved validation_v2 remains unrun",
            "breakaway_fit": deadzones,
            "coarse_transition_search": [item["details"] for item in coarse],
            "final_fit": details,
        }
    )
    (destination / "parameters.json").write_text(
        json.dumps(parameters, indent=2), encoding="utf-8"
    )
    runtime = {
        "implementation_required": True,
        "theta_stiffness": 0.0,
        "theta_friction_formula": "dynamic + (static - dynamic) * exp(-(abs(theta_dot) / transition_velocity)^2)",
        "actuator_state_formula": "u_state += (1 - exp(-dt / tau)) * (mapped_action - u_state)",
        "warning": "candidate.xml stores static friction only; runtime must implement both formulas",
        "parameters": {
            key: parameters[key]
            for key in (
                "theta_frictionloss_dynamic",
                "theta_frictionloss_static",
                "theta_stribeck_velocity_rad_s",
                "actuator_time_constant_s",
            )
        },
    }
    (destination / "runtime_actuator.json").write_text(
        json.dumps(runtime, indent=2), encoding="utf-8"
    )
    write_candidate_xml(HERE / "base_model.xml", destination / "candidate.xml", parameters)
    shutil.copy2(HERE / "base_model.xml", destination / "base_model.xml")
    shutil.copy2(HERE / "reserved_validation_v2.json", destination / "reserved_validation_v2.json")

    fitted = MemorySimulator(destination / "candidate.xml")
    reports = []
    for role, trials in (
        ("passive_damping", passive),
        ("legacy_powered_dynamics", old_active),
        ("actuator_memory_identification", identification),
    ):
        for trial in trials:
            predicted = fitted.run(trial, parameters, delay_steps=0)
            metrics = base.save_trial_report(destination / "simulations", trial, predicted)
            plot = destination / "simulations" / f"{trial.name}_angles.png"
            plot.replace(destination / "plots" / plot.name)
            reports.append({"role": role, "trial": trial.name, "file": str(trial.path), **metrics})
    (destination / "all_trial_rmse.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )

    grouped = {
        role: mean_metrics([item for item in reports if item["role"] == role])
        for role in (
            "passive_damping",
            "legacy_powered_dynamics",
            "actuator_memory_identification",
        )
    }
    summary = {
        "status": "development comparison only; reserved validation_v2 remains unrun",
        "parameters": {
            key: parameters[key]
            for key in (
                "K_tau_positive",
                "K_tau_negative",
                "b_theta",
                "b_alpha",
                "positive_deadzone_pwm",
                "negative_deadzone_pwm",
                "theta_stiffness",
                "theta_frictionloss_dynamic",
                "theta_frictionloss_static",
                "theta_stribeck_velocity_rad_s",
                "actuator_time_constant_s",
                "alpha_frictionloss",
            )
        },
        "fit_diagnostics": details,
        "mean_rmse": grouped,
    }
    (destination / "fit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (destination / "FIT_STATUS.md").write_text(
        "# V13 stiction-memory development candidate\n\n"
        "This candidate uses development records only. The reserved V2 validation has not been run.\n\n"
        f"- identification theta RMSE: {grouped['actuator_memory_identification']['theta_rmse_deg']:.3f} deg\n"
        f"- identification alpha RMSE: {grouped['actuator_memory_identification']['alpha_rmse_deg']:.3f} deg\n"
        f"- legacy powered theta RMSE: {grouped['legacy_powered_dynamics']['theta_rmse_deg']:.3f} deg\n"
        f"- passive alpha RMSE: {grouped['passive_damping']['alpha_rmse_deg']:.3f} deg\n"
        f"- positive dead zone: {parameters['positive_deadzone_pwm']:.3f} PWM\n"
        f"- negative dead zone: {parameters['negative_deadzone_pwm']:.3f} PWM\n"
        f"- actuator time constant: {parameters['actuator_time_constant_s']:.5f} s\n"
        f"- Jacobian condition number: {details['jacobian_condition']:.3g}\n\n"
        "Next step: inspect residuals and parameter identifiability. Freeze or reject the candidate before running validation_v2.\n",
        encoding="utf-8",
    )
    print("V13 memory development fit saved:", destination, flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    arguments = parser.parse_args()
    fit(arguments.archive_root.resolve(), arguments.output_root.resolve())


if __name__ == "__main__":
    main()
