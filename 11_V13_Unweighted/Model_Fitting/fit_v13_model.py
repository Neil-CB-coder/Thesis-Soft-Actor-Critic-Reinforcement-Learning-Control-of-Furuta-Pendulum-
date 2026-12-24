"""Fit the current unweighted V13 Furuta plant from accepted hardware trials."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = Path(
    r"C:\Users\Neil Christian\Documents\Thesis 2026\Furuta Technical Archive"
)
LOG_ROOT_REL = Path("11_V13_Unweighted/Hardware_Logs")

PASSIVE_RELATIVE = [
    "Passive_Damping/Side_A/passive_side_a_20261112_151022/trial.csv",
    "Passive_Damping/Side_A/passive_side_a_20261112_151145/trial.csv",
    "Passive_Damping/Side_A/passive_side_a_20261113_114829/trial.csv",
    "Passive_Damping/Side_B/passive_side_b_20261113_115300/trial.csv",
    "Passive_Damping/Side_B/passive_side_b_20261113_115325/trial.csv",
    "Passive_Damping/Side_B/passive_side_b_20261113_115349/trial.csv",
]

ACTIVE_RELATIVE = [
    "Calibration_Trials/p80/p80_20261113_133306/trial.csv",
    "Calibration_Trials/p80/p80_20261113_133450/trial.csv",
    "Calibration_Trials/n80/n80_20261113_133330/trial.csv",
    "Calibration_Trials/n80/n80_20261113_133515/trial.csv",
    "Calibration_Trials/p100/p100_20261113_133354/trial.csv",
    "Calibration_Trials/p100/p100_20261113_133540/trial.csv",
    "Calibration_Trials/n100/n100_20261113_133417/trial.csv",
    "Calibration_Trials/n100/n100_20261113_133601/trial.csv",
    "Delay_Calibration/delay_short/delay_short_20261113_135538/trial.csv",
    "Delay_Calibration/delay_reference/delay_reference_20261113_135617/trial.csv",
    "Delay_Calibration/delay_long/delay_long_20261113_135711/trial.csv",
]

EXCLUDED_RELATIVE = {
    "Passive_Damping/Side_A/passive_side_a_20261112_150940/trial.csv":
        "invalid passive release: initial displacement below protocol minimum",
    "Calibration_Trials/p60/p60_20261113_115837/trial.csv":
        "60 PWM low-response/dead-zone evidence; excluded from moving dynamics",
    "Calibration_Trials/n60/n60_20261113_131709/trial.csv":
        "no measurable movement",
    "Calibration_Trials/n60/n60_20261113_131839/trial.csv":
        "inconsistent low-amplitude breakaway response",
    "Calibration_Trials/n80/n80_20261113_131733/trial.csv":
        "no measurable movement",
    "Calibration_Trials/n80/n80_20261113_132149/trial.csv":
        "superseded by balanced repeat set",
    "Calibration_Trials/p80/p80_20261113_120258/trial.csv":
        "weak outlier relative to the repeatable p80 cluster",
    "Calibration_Trials/p100/p100_20261113_131754/trial.csv":
        "no measurable movement",
    "Calibration_Trials/p100/p100_20261113_132208/trial.csv":
        "superseded by balanced repeat set",
    "Calibration_Trials/n100/n100_20261113_132238/trial.csv":
        "superseded by balanced repeat set",
}


@dataclass
class Trial:
    path: Path
    name: str
    time: np.ndarray
    theta: np.ndarray
    alpha: np.ndarray
    theta_dot: np.ndarray
    alpha_dot: np.ndarray
    pwm: np.ndarray

    def downsample(self, step: int = 2) -> "Trial":
        take = slice(None, None, step)
        return Trial(
            self.path,
            self.name,
            self.time[take],
            self.theta[take],
            self.alpha[take],
            self.theta_dot[take],
            self.alpha_dot[take],
            self.pwm[take],
        )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unwrap_device_time(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    output = np.empty_like(values)
    output[0] = values[0]
    offset = 0.0
    for index in range(1, len(values)):
        if values[index] + offset < output[index - 1] - 2**31:
            offset += 2**32
        output[index] = values[index] + offset
    return (output - output[0]) * 1e-6


def causal_velocity(time: np.ndarray, angle: np.ndarray, cutoff_hz: float = 15.0) -> np.ndarray:
    velocity = np.zeros_like(angle)
    for index in range(1, len(angle)):
        dt = time[index] - time[index - 1]
        if not 0.004 <= dt <= 0.05:
            velocity[index] = 0.0
            continue
        delta = (angle[index] - angle[index - 1] + np.pi) % (2.0 * np.pi) - np.pi
        raw = delta / dt
        smoothing = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * dt)
        velocity[index] = velocity[index - 1] + smoothing * (raw - velocity[index - 1])
    return velocity


def load_trial(path: Path) -> Trial:
    required = {
        "device_us", "theta_rad", "alpha_rad", "theta_dot_rad_s",
        "alpha_dot_rad_s", "applied_pwm", "fault", "armed",
    }
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: unexpected V13 CSV schema")
        rows = list(reader)
    if len(rows) < 100:
        raise ValueError(f"{path}: insufficient samples")
    if any(int(row["fault"]) != 0 for row in rows):
        raise ValueError(f"{path}: contains a firmware fault")
    if any(row["armed"].lower() not in {"true", "1"} for row in rows if int(row["applied_pwm"]) != 0):
        raise ValueError(f"{path}: powered samples were not armed")
    device = np.asarray([float(row["device_us"]) for row in rows])
    time = unwrap_device_time(device)
    if np.any(np.diff(time) <= 0.0) or np.max(np.diff(time)) > 0.05:
        raise ValueError(f"{path}: invalid device timestamps")
    theta = np.unwrap(np.asarray([float(row["theta_rad"]) for row in rows]))
    alpha = np.unwrap(np.asarray([float(row["alpha_rad"]) for row in rows]))
    if np.mean(alpha[:20]) < 0.0:
        alpha = alpha + 2.0 * np.pi
    return Trial(
        path=path.resolve(),
        name=path.parent.name,
        time=time,
        theta=theta,
        alpha=alpha,
        theta_dot=np.asarray([float(row["theta_dot_rad_s"]) for row in rows]),
        alpha_dot=np.asarray([float(row["alpha_dot_rad_s"]) for row in rows]),
        pwm=np.asarray([float(row["applied_pwm"]) for row in rows]),
    )


def trim_passive_to_release(trial: Trial) -> Trial:
    """Remove the manual pre-release hold from a passive-decay record."""
    speed_deg_s = np.abs(np.degrees(causal_velocity(trial.time, trial.alpha)))
    sustained = np.convolve(
        (speed_deg_s > 20.0).astype(np.int64),
        np.ones(5, dtype=np.int64),
        mode="same",
    )
    release_candidates = np.flatnonzero(sustained >= 3)
    if not len(release_candidates):
        raise ValueError(f"{trial.path}: passive release could not be detected")
    start = max(int(release_candidates[0]) - 3, 0)
    return Trial(
        path=trial.path,
        name=trial.name,
        time=trial.time[start:] - trial.time[start],
        theta=trial.theta[start:],
        alpha=trial.alpha[start:],
        theta_dot=trial.theta_dot[start:],
        alpha_dot=trial.alpha_dot[start:],
        pwm=trial.pwm[start:],
    )


class Simulator:
    def __init__(self, xml_path: Path):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.theta_qpos = int(self.model.joint("theta").qposadr[0])
        self.alpha_qpos = int(self.model.joint("alpha").qposadr[0])
        self.theta_dof = int(self.model.joint("theta").dofadr[0])
        self.alpha_dof = int(self.model.joint("alpha").dofadr[0])
        self.positive_motor = int(self.model.actuator("arm_motor_positive").id)
        self.negative_motor = int(self.model.actuator("arm_motor_negative").id)

    @staticmethod
    def map_pwm(pwm: np.ndarray, positive_deadzone: float, negative_deadzone: float) -> np.ndarray:
        mapped = np.zeros_like(pwm, dtype=np.float64)
        positive = pwm > positive_deadzone
        negative = pwm < -negative_deadzone
        mapped[positive] = (pwm[positive] - positive_deadzone) / (255.0 - positive_deadzone)
        mapped[negative] = (pwm[negative] + negative_deadzone) / (255.0 - negative_deadzone)
        return mapped

    def run(self, trial: Trial, parameters: dict[str, float], delay_steps: int) -> np.ndarray:
        model = self.model
        model.dof_damping[self.theta_dof] = parameters["b_theta"]
        model.dof_damping[self.alpha_dof] = parameters["b_alpha"]
        model.jnt_stiffness[model.joint("theta").id] = parameters["theta_stiffness"]
        model.dof_frictionloss[self.theta_dof] = parameters["theta_frictionloss"]
        model.actuator_gear[self.positive_motor, 0] = parameters["K_tau_positive"]
        model.actuator_gear[self.negative_motor, 0] = parameters["K_tau_negative"]
        data = self.mj.MjData(model)
        data.qpos[self.theta_qpos] = trial.theta[0]
        data.qpos[self.alpha_qpos] = np.pi - trial.alpha[0]
        if trial.name.startswith("passive_"):
            # The decay trial begins immediately before manual release.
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
                data.ctrl[self.positive_motor] = max(command, 0.0)
                data.ctrl[self.negative_motor] = min(command, 0.0)
                while target - data.time > 1e-10:
                    model.opt.timestep = min(0.002, target - data.time)
                    self.mj.mj_step(model, data)
            output[index, 1] = data.qpos[self.theta_qpos]
            output[index, 2] = np.pi - data.qpos[self.alpha_qpos]
        model.opt.timestep = 0.002
        output[:, 3] = causal_velocity(trial.time, output[:, 1])
        output[:, 4] = causal_velocity(trial.time, output[:, 2])
        if not np.isfinite(output).all():
            raise ValueError(f"nonfinite simulation for {trial.name}")
        return output


def fit_alpha_damping(simulator: Simulator, trials: list[Trial]) -> tuple[float, dict]:
    from scipy.optimize import least_squares

    working = [trial.downsample() for trial in trials]
    base = {
        "K_tau_positive": 0.3208941854025745,
        "K_tau_negative": 0.3614549118199499,
        "b_theta": 0.04710778682425144,
        "b_alpha": 0.001543,
        "positive_deadzone_pwm": 50.0,
        "negative_deadzone_pwm": 60.0,
        "theta_stiffness": 0.013106442004180584,
        "theta_frictionloss": 0.0016823806751752512,
    }

    def residual(log_value: np.ndarray) -> np.ndarray:
        parameters = dict(base)
        parameters["b_alpha"] = float(np.exp(log_value[0]))
        errors = []
        for trial in working:
            predicted = simulator.run(trial, parameters, delay_steps=0)
            scale = max(float(np.ptp(trial.alpha)), math.radians(10.0))
            errors.append((predicted[:, 2] - trial.alpha) / scale / math.sqrt(len(trial.time)))
        return np.concatenate(errors)

    searches = []
    for initial in (0.0005, 0.0015, 0.005):
        result = least_squares(
            residual,
            np.log([initial]),
            bounds=(np.log([1e-5]), np.log([0.05])),
            diff_step=0.002,
            max_nfev=100,
        )
        searches.append(result)
        print("alpha damping search", initial, "cost", result.cost, flush=True)
    best = min(searches, key=lambda item: item.cost)
    return float(np.exp(best.x[0])), {
        "cost": float(best.cost),
        "converged": bool(best.success),
        "at_search_boundary": bool(np.any(best.active_mask)),
        "searches": [
            {"initial": initial, "value": float(np.exp(result.x[0])), "cost": float(result.cost), "success": bool(result.success)}
            for initial, result in zip((0.0005, 0.0015, 0.005), searches)
        ],
    }


def settled_shift_deg(trial: Trial) -> float:
    baseline = trial.theta[(trial.time >= 0.20) & (trial.time < 0.70)].mean()
    tail_start = max(float(trial.time[-1]) - 0.50, 0.0)
    tail = trial.theta[trial.time >= tail_start].mean()
    return math.degrees(tail - baseline)


def estimate_deadzones(trials: list[Trial]) -> dict[str, float]:
    points: dict[str, list[tuple[float, float]]] = {"positive": [], "negative": []}
    for trial in trials:
        # Only the matched, repeatable calibration pulses belong in the
        # breakaway regression.  The delay profiles use a different pulse
        # sequence and are reserved for the dynamic/delay fit below.
        if not trial.name.startswith(("p80_", "p100_", "n80_", "n100_")):
            continue
        peak = float(np.max(np.abs(trial.pwm)))
        if peak not in (80.0, 100.0) or np.count_nonzero(trial.pwm) == 0:
            continue
        shift = settled_shift_deg(trial)
        direction = "positive" if np.max(trial.pwm) > 0 else "negative"
        points[direction].append((peak, abs(shift)))
    output: dict[str, float] = {}
    for direction, values in points.items():
        if len(values) < 4:
            raise ValueError(f"insufficient repeatable {direction} pulse trials")
        x = np.asarray([item[0] for item in values])
        y = np.asarray([item[1] for item in values])
        slope, intercept = np.polyfit(x, y, 1)
        deadzone = float(np.clip(-intercept / slope, 1.0, 100.0))
        predicted = slope * x + intercept
        ss_res = float(np.sum((y - predicted) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        output[f"{direction}_deadzone_pwm"] = deadzone
        output[f"{direction}_slope_deg_per_pwm"] = float(slope)
        output[f"{direction}_r_squared"] = 1.0 - ss_res / ss_tot if ss_tot else 1.0
        output[f"{direction}_points"] = [[float(a), float(b)] for a, b in values]
    return output


def unpack_active(log_values: np.ndarray, b_alpha: float, deadzones: dict[str, float]) -> dict[str, float]:
    positive_gain, negative_gain, b_theta, stiffness, friction = np.exp(log_values)
    return {
        "K_tau_positive": float(positive_gain),
        "K_tau_negative": float(negative_gain),
        "b_theta": float(b_theta),
        "b_alpha": float(b_alpha),
        "positive_deadzone_pwm": float(deadzones["positive_deadzone_pwm"]),
        "negative_deadzone_pwm": float(deadzones["negative_deadzone_pwm"]),
        "theta_stiffness": float(stiffness),
        "theta_frictionloss": float(friction),
    }


def fit_active_candidate(
    simulator: Simulator,
    trials: list[Trial],
    passive_trials: list[Trial],
    b_alpha: float,
    deadzones: dict[str, float],
    delay_steps: int,
) -> tuple[dict[str, float], dict]:
    from scipy.optimize import least_squares

    # Jointly constrain the powered response and the unpowered arm reaction.
    # Without passive theta, the optimizer can make arm damping unrealistically
    # small while still matching the short powered pulses.
    working = [trial.downsample() for trial in trials + passive_trials]
    scales = [
        np.maximum(np.ptp(np.column_stack((trial.theta, trial.alpha)), axis=0), math.radians(5.0))
        for trial in working
    ]

    def residual(log_values: np.ndarray) -> np.ndarray:
        parameters = unpack_active(log_values, b_alpha, deadzones)
        errors = []
        for trial, scale in zip(working, scales):
            predicted = simulator.run(trial, parameters, delay_steps)
            angle_errors = (predicted[:, 1:3] - np.column_stack((trial.theta, trial.alpha))) / scale
            errors.append((angle_errors / math.sqrt(len(trial.time))).ravel())
        return np.concatenate(errors)

    initials = (
        (0.32, 0.36, 0.047, 0.013, 0.0017),
        (0.24, 0.30, 0.025, 0.008, 0.0008),
        (0.50, 0.55, 0.090, 0.025, 0.0030),
    )
    lower = np.log([0.05, 0.05, 0.001, 0.0001, 0.00001])
    upper = np.log([1.20, 1.20, 0.50, 0.10, 0.02])
    searches = []
    for initial in initials:
        result = least_squares(
            residual,
            np.log(initial),
            bounds=(lower, upper),
            diff_step=0.002,
            max_nfev=130,
        )
        searches.append(result)
        print("delay", delay_steps, "search", initial, "cost", result.cost, "success", result.success, flush=True)
    best = min(searches, key=lambda item: item.cost)
    parameters = unpack_active(best.x, b_alpha, deadzones)
    details = {
        "delay_steps": delay_steps,
        "cost": float(best.cost),
        "converged": bool(best.success),
        "jacobian_condition": float(np.linalg.cond(best.jac)),
        "at_search_boundary": bool(np.any(best.active_mask)),
        "searches": [
            {"initial": list(initial), "parameters": np.exp(result.x).tolist(), "cost": float(result.cost), "success": bool(result.success)}
            for initial, result in zip(initials, searches)
        ],
    }
    return parameters, details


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
    theta.set("frictionloss", str(parameters["theta_frictionloss"]))
    alpha.set("damping", str(parameters["b_alpha"]))
    positive.set("gear", str(parameters["K_tau_positive"]))
    negative.set("gear", str(parameters["K_tau_negative"]))
    # candidate.xml is stored under results/fit_<timestamp>/, two levels
    # below the shared, immutable mesh directory.
    tree.find("compiler").set("meshdir", "../../meshes")
    tree.write(destination, encoding="unicode")


def rmse_metrics(trial: Trial, predicted: np.ndarray) -> dict[str, float]:
    actual = np.column_stack((trial.theta, trial.alpha, trial.theta_dot, trial.alpha_dot))
    error = np.sqrt(np.mean((actual - predicted[:, 1:5]) ** 2, axis=0))
    values = np.degrees(error)
    return {
        "theta_rmse_deg": float(values[0]),
        "alpha_rmse_deg": float(values[1]),
        "theta_dot_rmse_deg_s": float(values[2]),
        "alpha_dot_rmse_deg_s": float(values[3]),
    }


def save_trial_report(destination: Path, trial: Trial, predicted: np.ndarray) -> dict[str, float]:
    metrics = rmse_metrics(trial, predicted)
    csv_path = destination / f"{trial.name}_simulation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "time_s", "hardware_theta_deg", "simulation_theta_deg",
            "hardware_alpha_deg", "simulation_alpha_deg", "applied_pwm",
        ])
        for index in range(len(trial.time)):
            writer.writerow([
                trial.time[index], math.degrees(trial.theta[index]), math.degrees(predicted[index, 1]),
                math.degrees(trial.alpha[index]), math.degrees(predicted[index, 2]), trial.pwm[index],
            ])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(trial.time, np.degrees(trial.theta), label="Hardware")
    axes[0].plot(trial.time, np.degrees(predicted[:, 1]), label="MuJoCo")
    axes[0].set_ylabel("theta (deg)")
    axes[0].legend()
    axes[1].plot(trial.time, np.degrees(trial.alpha), label="Hardware")
    axes[1].plot(trial.time, np.degrees(predicted[:, 2]), label="MuJoCo")
    axes[1].set_ylabel("alpha (deg)")
    axes[1].set_xlabel("time (s)")
    figure.suptitle(trial.name)
    figure.tight_layout()
    figure.savefig(destination / f"{trial.name}_angles.png", dpi=140)
    plt.close(figure)
    return metrics


def build_manifest(log_root: Path, passive: list[Path], active: list[Path]) -> dict:
    accepted = []
    for role, paths in (("passive_damping", passive), ("powered_dynamics", active)):
        for path in paths:
            accepted.append({"role": role, "path": str(path.resolve()), "sha256": sha256(path)})
    excluded = []
    for relative, reason in EXCLUDED_RELATIVE.items():
        path = log_root / relative
        excluded.append({
            "path": str(path.resolve()),
            "exists": path.exists(),
            "sha256": sha256(path) if path.exists() else None,
            "reason": reason,
        })
    return {
        "status": "development data manifest; held-out validation not collected or used",
        "accepted": accepted,
        "excluded": excluded,
    }


def fit(archive_root: Path, output_root: Path) -> Path:
    log_root = archive_root / LOG_ROOT_REL
    passive_paths = [log_root / relative for relative in PASSIVE_RELATIVE]
    active_paths = [log_root / relative for relative in ACTIVE_RELATIVE]
    missing = [path for path in passive_paths + active_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required fitting data:\n" + "\n".join(map(str, missing)))
    passive = [trim_passive_to_release(load_trial(path)) for path in passive_paths]
    active = [load_trial(path) for path in active_paths]

    stamp = datetime.now().strftime("fit_%Y%m%d_%H%M%S")
    destination = output_root / stamp
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "simulations").mkdir()
    (destination / "plots").mkdir()

    manifest = build_manifest(log_root, passive_paths, active_paths)
    (destination / "accepted_data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    simulator = Simulator(HERE / "base_model.xml")
    b_alpha, passive_details = fit_alpha_damping(simulator, passive)
    print("selected b_alpha", b_alpha, flush=True)
    deadzones = estimate_deadzones(active)
    print("deadzone estimates", deadzones, flush=True)

    candidates = []
    for delay_steps in (0, 1, 2):
        parameters, details = fit_active_candidate(
            simulator, active, passive, b_alpha, deadzones, delay_steps
        )
        candidates.append({"parameters": parameters, "details": details})
    selected = min(candidates, key=lambda item: item["details"]["cost"])
    parameters = dict(selected["parameters"])
    parameters.update({
        "post_telemetry_delay_steps": int(selected["details"]["delay_steps"]),
        "control_hz": 100,
        "model_status": "DEVELOPMENT CANDIDATE; held-out hardware validation required",
        "alpha_damping_fit": passive_details,
        "deadzone_fit": deadzones,
        "delay_candidate_comparison": [item["details"] for item in candidates],
    })
    (destination / "parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")
    (destination / "actuator_map.json").write_text(json.dumps({
        "input": "applied PWM telemetry divided by 255",
        "positive_deadzone_pwm": parameters["positive_deadzone_pwm"],
        "negative_deadzone_pwm": parameters["negative_deadzone_pwm"],
        "K_tau_positive": parameters["K_tau_positive"],
        "K_tau_negative": parameters["K_tau_negative"],
        "post_telemetry_delay_steps": parameters["post_telemetry_delay_steps"],
        "mapping": "direction-specific dead-zone removal followed by one-sided MuJoCo motors",
    }, indent=2), encoding="utf-8")
    write_candidate_xml(HERE / "base_model.xml", destination / "candidate.xml", parameters)
    shutil.copy2(HERE / "base_model.xml", destination / "base_model.xml")

    fitted_simulator = Simulator(destination / "candidate.xml")
    reports = []
    for role, trials in (("passive_damping", passive), ("powered_dynamics", active)):
        for trial in trials:
            predicted = fitted_simulator.run(trial, parameters, parameters["post_telemetry_delay_steps"])
            report_dir = destination / "simulations"
            metrics = save_trial_report(report_dir, trial, predicted)
            source_plot = report_dir / f"{trial.name}_angles.png"
            source_plot.replace(destination / "plots" / source_plot.name)
            reports.append({"role": role, "trial": trial.name, "file": str(trial.path), **metrics})
    (destination / "all_trial_rmse.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")

    active_reports = [item for item in reports if item["role"] == "powered_dynamics"]
    passive_reports = [item for item in reports if item["role"] == "passive_damping"]
    summary = {
        "selected_delay_steps": parameters["post_telemetry_delay_steps"],
        "selected_cost": selected["details"]["cost"],
        "parameters": {key: parameters[key] for key in (
            "K_tau_positive", "K_tau_negative", "b_theta", "b_alpha",
            "positive_deadzone_pwm", "negative_deadzone_pwm",
            "theta_stiffness", "theta_frictionloss",
        )},
        "mean_powered_rmse": {
            key: float(np.mean([item[key] for item in active_reports]))
            for key in ("theta_rmse_deg", "alpha_rmse_deg", "theta_dot_rmse_deg_s", "alpha_dot_rmse_deg_s")
        },
        "mean_passive_rmse": {
            key: float(np.mean([item[key] for item in passive_reports]))
            for key in ("theta_rmse_deg", "alpha_rmse_deg", "theta_dot_rmse_deg_s", "alpha_dot_rmse_deg_s")
        },
    }
    (destination / "fit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (destination / "FIT_STATUS.md").write_text(
        "# V13 unweighted development fit\n\n"
        "The model has been fitted only to development calibration data. It is not validated.\n\n"
        f"- selected post-telemetry delay: {parameters['post_telemetry_delay_steps']} sample(s) at 100 Hz\n"
        f"- positive dead zone: {parameters['positive_deadzone_pwm']:.3f} PWM\n"
        f"- negative dead zone: {parameters['negative_deadzone_pwm']:.3f} PWM\n"
        f"- mean powered theta RMSE: {summary['mean_powered_rmse']['theta_rmse_deg']:.3f} deg\n"
        f"- mean powered alpha RMSE: {summary['mean_powered_rmse']['alpha_rmse_deg']:.3f} deg\n\n"
        "Next step: freeze these artifacts, then collect the reserved validation profile once.\n",
        encoding="utf-8",
    )
    print("V13 development fit saved:", destination, flush=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-root", type=Path, default=HERE / "results")
    arguments = parser.parse_args()
    fit(arguments.archive_root.resolve(), arguments.output_root.resolve())


if __name__ == "__main__":
    main()
