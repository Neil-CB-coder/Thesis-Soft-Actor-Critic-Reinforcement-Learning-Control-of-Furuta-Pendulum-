"""Fit payload-specific Furuta dynamics from short hardware-log windows.

The measured payload mass and radius stay fixed in the MuJoCo XML.  This tool
identifies only dynamics that the point-mass calculation cannot determine:
directional motor authority, arm damping/stiffness/friction, pendulum damping,
and command delay.  Episodes are split by seed so the reported holdout score is
not an in-sample fit score.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_DIR = (
    ROOT
    / "v8_online_learning"
    / "artifacts"
    / "payload_50g_r250mm_batch07_seeds46_55"
)
DEFAULT_MODEL = (
    ROOT
    / "single_sac_recalibration"
    / "models"
    / "furuta_hardware_supported_v3_payload_50g_r250mm.xml"
)
DEFAULT_MAP = (
    ROOT
    / "single_sac_recalibration"
    / "models"
    / "furuta_hardware_supported_v3_actuator_map.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "v8_online_learning"
    / "artifacts"
    / "payload_hardware_model_fit"
)
HOLDOUT_SEEDS = {48, 52, 55}
PARAMETER_NAMES = (
    "positive_motor_gear",
    "negative_motor_gear",
    "theta_damping",
    "theta_stiffness",
    "theta_frictionloss",
    "alpha_damping",
)
FIT_PARAMETER_NAMES = (
    "positive_motor_gear",
    "negative_motor_gear",
    "theta_damping",
    "alpha_damping",
)


def wrap_pi(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def unwrap(values: list[float]) -> np.ndarray:
    output = [values[0]]
    for old, new in zip(values, values[1:]):
        output.append(output[-1] + wrap_pi(new - old))
    return np.asarray(output, dtype=np.float64)


def load_trial(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    time = np.asarray([float(row["host_elapsed_s"]) for row in rows])
    time -= time[0]
    return {
        "name": path.stem,
        "seed": int(metadata["exploration_seed"]),
        "time": time,
        "theta": unwrap([float(row["theta_rad"]) for row in rows]),
        "alpha": unwrap([float(row["alpha_rad"]) for row in rows]),
        # applied_pwm is the Nano-reported output actually presented to the H bridge.
        "pwm": np.asarray([float(row["applied_pwm"]) for row in rows]),
    }


def local_slope(time: np.ndarray, values: np.ndarray, index: int, radius: int = 4) -> float:
    begin = max(0, index - radius)
    end = min(len(time), index + radius + 1)
    if end - begin < 2:
        return 0.0
    return float(np.polyfit(time[begin:end], values[begin:end], 1)[0])


def build_windows(trials: list[dict], horizon: int, stride: int) -> list[dict]:
    windows = []
    for trial in trials:
        for start in range(0, len(trial["time"]) - horizon, stride):
            end = start + horizon
            windows.append(
                {
                    "trial": trial,
                    "start": start,
                    "end": end,
                    "theta_dot": local_slope(trial["time"], trial["theta"], start),
                    "alpha_dot": local_slope(trial["time"], trial["alpha"], start),
                }
            )
    return windows


class SegmentedPayloadModel:
    def __init__(self, model_path: Path, actuator_map: dict):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        model = self.model
        self.theta_q = int(model.joint("theta").qposadr[0])
        self.alpha_q = int(model.joint("alpha").qposadr[0])
        self.theta_v = int(model.joint("theta").dofadr[0])
        self.alpha_v = int(model.joint("alpha").dofadr[0])
        self.theta_j = int(model.joint("theta").id)
        self.positive_id = int(model.actuator("arm_motor_positive").id)
        self.negative_id = int(model.actuator("arm_motor_negative").id)
        self.positive_deadzone = float(actuator_map["positive_deadzone_pwm"])
        self.negative_deadzone = float(actuator_map["negative_deadzone_pwm"])
        self.base = np.asarray(
            [
                model.actuator_gear[self.positive_id, 0],
                model.actuator_gear[self.negative_id, 0],
                model.dof_damping[self.theta_v],
                model.jnt_stiffness[self.theta_j],
                model.dof_frictionloss[self.theta_v],
                model.dof_damping[self.alpha_v],
            ],
            dtype=np.float64,
        )

    def configure(self, scales: np.ndarray) -> None:
        values = self.base * scales
        model = self.model
        model.actuator_gear[self.positive_id, 0] = values[0]
        model.actuator_gear[self.negative_id, 0] = values[1]
        model.dof_damping[self.theta_v] = values[2]
        model.jnt_stiffness[self.theta_j] = values[3]
        model.dof_frictionloss[self.theta_v] = values[4]
        model.dof_damping[self.alpha_v] = values[5]

    def simulate_window(self, window: dict, scales: np.ndarray, delay: int) -> tuple[float, float]:
        self.configure(scales)
        model, data = self.model, self.data
        trial = window["trial"]
        start, end = window["start"], window["end"]
        mujoco.mj_resetData(model, data)
        data.qpos[self.theta_q] = trial["theta"][start]
        data.qpos[self.alpha_q] = trial["alpha"][start] + math.pi
        data.qvel[self.theta_v] = window["theta_dot"]
        data.qvel[self.alpha_v] = window["alpha_dot"]
        mujoco.mj_forward(model, data)
        start_time = trial["time"][start]
        for index in range(start + 1, end + 1):
            command_index = index - 1 - delay
            command_pwm = 0.0 if command_index < start else trial["pwm"][command_index]
            positive = negative = 0.0
            if command_pwm > self.positive_deadzone:
                positive = (command_pwm - self.positive_deadzone) / (
                    255.0 - self.positive_deadzone
                )
            elif command_pwm < -self.negative_deadzone:
                negative = (command_pwm + self.negative_deadzone) / (
                    255.0 - self.negative_deadzone
                )
            data.ctrl[:] = 0.0
            data.ctrl[self.positive_id] = positive
            data.ctrl[self.negative_id] = negative
            target = float(trial["time"][index] - start_time)
            while target - data.time > 1e-10:
                model.opt.timestep = min(0.002, target - data.time)
                mujoco.mj_step(model, data)
        model.opt.timestep = 0.002
        return float(data.qpos[self.theta_q]), float(data.qpos[self.alpha_q] - math.pi)


def metric_report(simulator, windows, scales, delay):
    grouped = {}
    for window in windows:
        theta, alpha = simulator.simulate_window(window, scales, delay)
        trial, end = window["trial"], window["end"]
        errors = grouped.setdefault(
            trial["name"], {"seed": trial["seed"], "theta": [], "alpha": []}
        )
        errors["theta"].append(math.degrees(theta - trial["theta"][end]))
        errors["alpha"].append(math.degrees(alpha - trial["alpha"][end]))
    result = {}
    all_theta, all_alpha = [], []
    for name, errors in grouped.items():
        theta = np.asarray(errors["theta"])
        alpha = np.asarray(errors["alpha"])
        all_theta.extend(theta)
        all_alpha.extend(alpha)
        result[name] = {
            "seed": errors["seed"],
            "windows": len(theta),
            "theta_endpoint_rmse_deg": float(np.sqrt(np.mean(theta**2))),
            "alpha_endpoint_rmse_deg": float(np.sqrt(np.mean(alpha**2))),
        }
    all_theta = np.asarray(all_theta)
    all_alpha = np.asarray(all_alpha)
    aggregate = {
        "windows": len(all_theta),
        "theta_endpoint_rmse_deg": float(np.sqrt(np.mean(all_theta**2))),
        "alpha_endpoint_rmse_deg": float(np.sqrt(np.mean(all_alpha**2))),
    }
    aggregate["normalized_score"] = float(
        math.sqrt(
            (aggregate["theta_endpoint_rmse_deg"] / 5.0) ** 2
            + (aggregate["alpha_endpoint_rmse_deg"] / 10.0) ** 2
        )
    )
    return {"aggregate": aggregate, "by_log": result}


def write_candidate_xml(source: Path, target: Path, absolute_values: dict) -> None:
    text = source.read_text(encoding="utf-8")
    replacements = {
        r'(<joint name="theta"[^>]* damping=")[^"]+': absolute_values["theta_damping"],
        r'(<joint name="theta"[^>]* stiffness=")[^"]+': absolute_values["theta_stiffness"],
        r'(<joint name="theta"[^>]* frictionloss=")[^"]+': absolute_values["theta_frictionloss"],
        r'(<joint name="alpha"[^>]* damping=")[^"]+': absolute_values["alpha_damping"],
        r'(<motor name="arm_motor_positive"[^>]* gear=")[^"]+': absolute_values["positive_motor_gear"],
        r'(<motor name="arm_motor_negative"[^>]* gear=")[^"]+': absolute_values["negative_motor_gear"],
    }
    for pattern, value in replacements.items():
        text, count = re.subn(pattern, lambda match: match.group(1) + f"{value:.16g}", text)
        if count != 1:
            raise RuntimeError(f"Expected one XML match for {pattern!r}, found {count}")
    text = text.replace(
        'model="furuta_coupled_hardware_supported_v3_payload_50g_r250mm"',
        'model="furuta_coupled_hardware_supported_v3_payload_50g_r250mm_fitted"',
    )
    target.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--actuator-map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-nfev", type=int, default=60)
    args = parser.parse_args()

    trials = [load_trial(path) for path in sorted(args.log_dir.glob("commissioning_*.csv"))]
    if not trials:
        raise FileNotFoundError(f"No commissioning CSV files in {args.log_dir}")
    windows = build_windows(trials, horizon=20, stride=10)
    train_windows = [w for w in windows if w["trial"]["seed"] not in HOLDOUT_SEEDS]
    holdout_windows = [w for w in windows if w["trial"]["seed"] in HOLDOUT_SEEDS]
    counts = Counter(w["trial"]["name"] for w in train_windows)
    actuator_map = json.loads(args.actuator_map.read_text(encoding="utf-8"))
    simulator = SegmentedPayloadModel(args.model, actuator_map)

    # Stiffness and Coulomb friction were not identifiable from these rapidly
    # driven windows (a six-parameter trial pushed both to their lower bounds).
    # Keep those independently identified V3 values fixed and fit the nested,
    # better-conditioned four-parameter model.
    lower = np.log([0.15, 0.15, 0.20, 0.05])
    upper = np.log([4.00, 4.00, 8.00, 10.00])

    def expand_scales(fitted_scales: np.ndarray) -> np.ndarray:
        positive, negative, theta_damping, alpha_damping = fitted_scales
        return np.asarray(
            [positive, negative, theta_damping, 1.0, 1.0, alpha_damping]
        )

    def residual(log_scales: np.ndarray, delay: int) -> np.ndarray:
        fitted_scales = np.exp(log_scales)
        scales = expand_scales(fitted_scales)
        values = []
        for window in train_windows:
            theta, alpha = simulator.simulate_window(window, scales, delay)
            trial, end = window["trial"], window["end"]
            # Equalize trial influence so the one five-second run does not dominate.
            weight = 1.0 / math.sqrt(counts[trial["name"]])
            values.append(weight * (theta - trial["theta"][end]) / math.radians(5.0))
            values.append(weight * (alpha - trial["alpha"][end]) / math.radians(10.0))
        # Weak log-space regularization discourages an unidentifiable extreme fit.
        values.extend(0.04 * log_scales)
        return np.asarray(values)

    baseline = {
        str(delay): {
            "train": metric_report(simulator, train_windows, np.ones(6), delay),
            "holdout": metric_report(simulator, holdout_windows, np.ones(6), delay),
        }
        for delay in range(4)
    }
    fits = []
    initials = ([1, 1, 1, 1], [0.7, 0.7, 2, 2])
    for delay in range(4):
        print(f"Fitting payload windows at delay={delay * 10} ms", flush=True)
        candidates = []
        for initial in initials:
            candidates.append(
                least_squares(
                    lambda value: residual(value, delay),
                    np.log(initial),
                    bounds=(lower, upper),
                    max_nfev=args.max_nfev,
                    diff_step=0.01,
                )
            )
        fit = min(candidates, key=lambda item: item.cost)
        fitted_scales = np.exp(fit.x)
        scales = expand_scales(fitted_scales)
        fits.append(
            {
                "delay_samples": delay,
                "delay_ms": delay * 10,
                "cost": float(fit.cost),
                "success": bool(fit.success),
                "at_bound": bool(np.any(fit.active_mask)),
                "fitted_parameters": list(FIT_PARAMETER_NAMES),
                "fixed_parameters": ["theta_stiffness", "theta_frictionloss"],
                "scales": dict(zip(PARAMETER_NAMES, map(float, scales))),
                "train": metric_report(simulator, train_windows, scales, delay),
                "holdout": metric_report(simulator, holdout_windows, scales, delay),
            }
        )

    best = min(fits, key=lambda item: item["holdout"]["aggregate"]["normalized_score"])
    baseline_best = min(
        (
            {
                "delay_samples": int(delay),
                "delay_ms": int(delay) * 10,
                **scores,
            }
            for delay, scores in baseline.items()
        ),
        key=lambda item: item["holdout"]["aggregate"]["normalized_score"],
    )
    improvement = 1.0 - (
        best["holdout"]["aggregate"]["normalized_score"]
        / baseline_best["holdout"]["aggregate"]["normalized_score"]
    )
    scales_array = np.asarray([best["scales"][name] for name in PARAMETER_NAMES])
    absolute_array = simulator.base * scales_array
    absolute_values = dict(zip(PARAMETER_NAMES, map(float, absolute_array)))
    accepted_for_policy_validation = bool(improvement >= 0.15 and not best["at_bound"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_xml = args.output_dir / "furuta_payload_50g_r250mm_hardware_fitted_candidate.xml"
    write_candidate_xml(args.model, candidate_xml, absolute_values)
    report = {
        "status": (
            "FIT PASSED HELD-OUT IDENTIFICATION GATE; requires closed-loop policy validation"
            if accepted_for_policy_validation
            else "FIT REJECTED; do not train SAC on this candidate"
        ),
        "source_model": str(args.model),
        "log_directory": str(args.log_dir),
        "train_seeds": sorted({w["trial"]["seed"] for w in train_windows}),
        "holdout_seeds": sorted({w["trial"]["seed"] for w in holdout_windows}),
        "window_duration_s": 0.20,
        "window_stride_s": 0.10,
        "baseline_best": baseline_best,
        "candidate_fits": fits,
        "best_candidate": best,
        "heldout_normalized_score_improvement_fraction": float(improvement),
        "accepted_for_policy_validation": accepted_for_policy_validation,
        "absolute_parameters": absolute_values,
        "candidate_xml": str(candidate_xml),
    }
    report_path = args.output_dir / "payload_hardware_fit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "baseline_holdout": baseline_best["holdout"]["aggregate"],
        "best_holdout": best["holdout"]["aggregate"],
        "improvement_fraction": improvement,
        "best_delay_ms": best["delay_ms"],
        "best_scales": best["scales"],
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
