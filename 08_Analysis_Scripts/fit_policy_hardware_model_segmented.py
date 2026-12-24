"""Short-window system identification from powered SAC hardware logs."""

import csv
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares


ROOT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")
PACKAGE = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13")
LOG_DIR = PACKAGE / "HARDWARE_DEPLOYMENT" / "hardware_logs"
MODEL_PATH = PACKAGE / "models" / "furuta_hardware_supported_v3.xml"
MAP_PATH = PACKAGE / "models" / "furuta_hardware_supported_v3_actuator_map.json"
LOG_PATHS = [
    LOG_DIR / "commissioning_20260930_110534.csv",
    LOG_DIR / "commissioning_20260930_111747.csv",
    LOG_DIR / "commissioning_20261002_152615.csv",
]


def wrap_pi(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


def unwrap(values):
    output = [values[0]]
    for old, new in zip(values, values[1:]):
        output.append(output[-1] + wrap_pi(new - old))
    return np.asarray(output)


def load(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    time = np.asarray([float(row["host_elapsed_s"]) for row in rows])
    time -= time[0]
    return {
        "name": path.stem,
        "time": time,
        "theta": np.asarray([float(row["theta_rad"]) for row in rows]),
        "alpha": unwrap([float(row["alpha_rad"]) for row in rows]),
        "pwm": np.asarray([float(row["requested_pwm"]) for row in rows]),
    }


TRIALS = [load(path) for path in LOG_PATHS]
ACTUATOR_MAP = json.loads(MAP_PATH.read_text(encoding="utf-8"))


def local_slope(time, values, index, radius=4):
    begin = max(0, index - radius)
    end = min(len(time), index + radius + 1)
    return float(np.polyfit(time[begin:end], values[begin:end], 1)[0])


WINDOWS = []
for trial in TRIALS:
    horizon = 20  # approximately 0.20 seconds
    stride = 10
    for start in range(0, len(trial["time"]) - horizon, stride):
        end = start + horizon
        WINDOWS.append({
            "trial": trial,
            "start": start,
            "end": end,
            "theta_dot": local_slope(trial["time"], trial["theta"], start),
            "alpha_dot": local_slope(trial["time"], trial["alpha"], start),
        })

FIT_WINDOWS = [
    window for window in WINDOWS
    if window["trial"]["name"] != "commissioning_20261002_152615"
]


class SegmentedModel:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        model = self.model
        self.theta_q = int(model.joint("theta").qposadr[0])
        self.alpha_q = int(model.joint("alpha").qposadr[0])
        self.theta_v = int(model.joint("theta").dofadr[0])
        self.alpha_v = int(model.joint("alpha").dofadr[0])
        self.positive_id = int(model.actuator("arm_motor_positive").id)
        self.negative_id = int(model.actuator("arm_motor_negative").id)
        self.base = {
            "positive_gear": float(model.actuator_gear[self.positive_id, 0]),
            "negative_gear": float(model.actuator_gear[self.negative_id, 0]),
            "theta_damping": float(model.dof_damping[self.theta_v]),
            "alpha_damping": float(model.dof_damping[self.alpha_v]),
        }

    def configure(self, scales):
        positive, negative, theta_damping, alpha_damping = scales
        self.model.actuator_gear[self.positive_id, 0] = self.base["positive_gear"] * positive
        self.model.actuator_gear[self.negative_id, 0] = self.base["negative_gear"] * negative
        self.model.dof_damping[self.theta_v] = self.base["theta_damping"] * theta_damping
        self.model.dof_damping[self.alpha_v] = self.base["alpha_damping"] * alpha_damping

    def simulate_window(self, window, scales, delay):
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
        positive_deadzone = float(ACTUATOR_MAP["positive_deadzone_pwm"])
        negative_deadzone = float(ACTUATOR_MAP["negative_deadzone_pwm"])
        start_time = trial["time"][start]
        for index in range(start + 1, end + 1):
            command_index = index - 1 - delay
            command_pwm = 0.0 if command_index < start else trial["pwm"][command_index]
            positive = negative = 0.0
            if command_pwm > positive_deadzone:
                positive = (command_pwm - positive_deadzone) / (255.0 - positive_deadzone)
            elif command_pwm < -negative_deadzone:
                negative = (command_pwm + negative_deadzone) / (255.0 - negative_deadzone)
            data.ctrl[:] = 0.0
            data.ctrl[self.positive_id] = positive
            data.ctrl[self.negative_id] = negative
            target = float(trial["time"][index] - start_time)
            while target - data.time > 1e-10:
                model.opt.timestep = min(0.002, target - data.time)
                mujoco.mj_step(model, data)
        model.opt.timestep = 0.002
        return float(data.qpos[self.theta_q]), float(data.qpos[self.alpha_q] - math.pi)


simulator = SegmentedModel()


def residual(log_scales, delay):
    scales = np.exp(log_scales)
    values = []
    for window in FIT_WINDOWS:
        theta, alpha = simulator.simulate_window(window, scales, delay)
        trial, end = window["trial"], window["end"]
        values.append((theta - trial["theta"][end]) / math.radians(5.0))
        values.append((alpha - trial["alpha"][end]) / math.radians(10.0))
    return np.asarray(values)


def metrics(scales, delay):
    grouped = {trial["name"]: {"theta": [], "alpha": []} for trial in TRIALS}
    for window in WINDOWS:
        theta, alpha = simulator.simulate_window(window, scales, delay)
        trial, end = window["trial"], window["end"]
        grouped[trial["name"]]["theta"].append(math.degrees(theta - trial["theta"][end]))
        grouped[trial["name"]]["alpha"].append(math.degrees(alpha - trial["alpha"][end]))
    result = {}
    for name, errors in grouped.items():
        result[name] = {
            "windows": len(errors["theta"]),
            "theta_endpoint_rmse_deg": float(np.sqrt(np.mean(np.asarray(errors["theta"]) ** 2))),
            "alpha_endpoint_rmse_deg": float(np.sqrt(np.mean(np.asarray(errors["alpha"]) ** 2))),
        }
    return result


baseline = {str(delay): metrics(np.ones(4), delay) for delay in range(5)}
fits = []
lower = np.log([0.20, 0.20, 0.20, 0.02])
upper = np.log([6.00, 6.00, 10.00, 20.00])
for delay in range(5):
    print(f"Fitting segmented delay={delay}", flush=True)
    candidates = []
    for initial in ([1, 1, 1, 1], [2, 2, 2, 0.7], [4, 4, 4, 0.5]):
        fit = least_squares(
            lambda value: residual(value, delay),
            np.log(initial),
            bounds=(lower, upper),
            max_nfev=45,
            diff_step=0.01,
        )
        candidates.append(fit)
    fit = min(candidates, key=lambda item: item.cost)
    scales = np.exp(fit.x)
    fits.append({
        "delay_samples": delay,
        "delay_ms": delay * 10,
        "cost": float(fit.cost),
        "success": bool(fit.success),
        "at_bound": bool(np.any(fit.active_mask)),
        "scales": {
            "positive_motor_gear": float(scales[0]),
            "negative_motor_gear": float(scales[1]),
            "theta_damping": float(scales[2]),
            "alpha_damping": float(scales[3]),
        },
        "window_errors": metrics(scales, delay),
    })

best = min(fits, key=lambda item: item["cost"])
report = {
    "window_duration_s": 0.20,
    "window_stride_s": 0.10,
    "fit_window_count": len(FIT_WINDOWS),
    "holdout_window_count": len(WINDOWS) - len(FIT_WINDOWS),
    "holdout_log": "commissioning_20261002_152615",
    "model": str(MODEL_PATH),
    "baseline_window_errors": baseline,
    "candidate_fits": fits,
    "best_candidate": best,
    "status": "IDENTIFICATION CANDIDATE; must pass held-out replay before retraining",
}
out = ROOT / "policy_hardware_model_segmented_fit.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(best, indent=2))
print(out)
