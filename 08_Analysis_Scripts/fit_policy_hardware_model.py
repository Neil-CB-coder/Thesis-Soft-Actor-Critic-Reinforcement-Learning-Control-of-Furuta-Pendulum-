"""Fit the V8 MuJoCo motor/damping parameters to powered policy logs."""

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
LOGS = [
    LOG_DIR / "commissioning_20260930_110534.csv",  # corrected Stage 3
    LOG_DIR / "commissioning_20260930_111747.csv",  # successful Stage 4
    LOG_DIR / "commissioning_20261002_152615.csv",  # rejected Stage 4B
]


def wrap_pi(value):
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def unwrap(values):
    result = [values[0]]
    for previous, current in zip(values, values[1:]):
        result.append(result[-1] + wrap_pi(current - previous))
    return np.asarray(result)


def load_log(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    time = np.asarray([float(row["host_elapsed_s"]) for row in rows])
    time -= time[0]
    theta = np.asarray([float(row["theta_rad"]) for row in rows])
    alpha = unwrap([float(row["alpha_rad"]) for row in rows])
    pwm = np.asarray([float(row["requested_pwm"]) for row in rows])
    return {"path": path, "time": time, "theta": theta, "alpha": alpha, "pwm": pwm}


TRIALS = [load_log(path) for path in LOGS]
ACTUATOR_MAP = json.loads(MAP_PATH.read_text(encoding="utf-8"))


class ReplayModel:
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

    def replay(self, trial, scales, delay_steps):
        model, data = self.model, self.data
        positive_scale, negative_scale, theta_scale, alpha_scale = scales
        model.actuator_gear[self.positive_id, 0] = self.base["positive_gear"] * positive_scale
        model.actuator_gear[self.negative_id, 0] = self.base["negative_gear"] * negative_scale
        model.dof_damping[self.theta_v] = self.base["theta_damping"] * theta_scale
        model.dof_damping[self.alpha_v] = self.base["alpha_damping"] * alpha_scale
        mujoco.mj_resetData(model, data)

        time, theta, alpha, pwm = (
            trial["time"], trial["theta"], trial["alpha"], trial["pwm"]
        )
        count = min(6, len(time))
        data.qpos[self.theta_q] = theta[0]
        data.qpos[self.alpha_q] = alpha[0] + math.pi
        data.qvel[self.theta_v] = np.polyfit(time[:count], theta[:count], 1)[0]
        data.qvel[self.alpha_v] = np.polyfit(time[:count], alpha[:count], 1)[0]
        mujoco.mj_forward(model, data)

        predicted_theta = np.empty_like(theta)
        predicted_alpha = np.empty_like(alpha)
        predicted_theta[0] = data.qpos[self.theta_q]
        predicted_alpha[0] = data.qpos[self.alpha_q] - math.pi
        positive_deadzone = float(ACTUATOR_MAP["positive_deadzone_pwm"])
        negative_deadzone = float(ACTUATOR_MAP["negative_deadzone_pwm"])

        for index in range(1, len(time)):
            command_index = index - 1 - int(delay_steps)
            command_pwm = 0.0 if command_index < 0 else pwm[command_index]
            positive = negative = 0.0
            if command_pwm > positive_deadzone:
                positive = (command_pwm - positive_deadzone) / (255.0 - positive_deadzone)
            elif command_pwm < -negative_deadzone:
                negative = (command_pwm + negative_deadzone) / (255.0 - negative_deadzone)
            data.ctrl[:] = 0.0
            data.ctrl[self.positive_id] = positive
            data.ctrl[self.negative_id] = negative
            target = float(time[index])
            while target - data.time > 1e-10:
                model.opt.timestep = min(0.002, target - data.time)
                mujoco.mj_step(model, data)
            predicted_theta[index] = data.qpos[self.theta_q]
            predicted_alpha[index] = data.qpos[self.alpha_q] - math.pi
        model.opt.timestep = 0.002
        return predicted_theta, predicted_alpha


def errors(trial, prediction):
    predicted_theta, predicted_alpha = prediction
    theta_error = np.degrees(predicted_theta - trial["theta"])
    alpha_error = np.degrees(predicted_alpha - trial["alpha"])
    return {
        "theta_rmse_deg": float(np.sqrt(np.mean(theta_error**2))),
        "alpha_rmse_deg": float(np.sqrt(np.mean(alpha_error**2))),
        "theta_final_error_deg": float(theta_error[-1]),
        "alpha_final_error_deg": float(alpha_error[-1]),
    }


simulator = ReplayModel()


def residual(log_scales, delay_steps):
    scales = np.exp(log_scales)
    chunks = []
    for trial in TRIALS:
        predicted_theta, predicted_alpha = simulator.replay(trial, scales, delay_steps)
        # Downsample residuals while preserving every trial endpoint.
        indices = np.unique(np.r_[np.arange(0, len(trial["time"]), 3), len(trial["time"]) - 1])
        chunks.append((predicted_theta[indices] - trial["theta"][indices]) / math.radians(35.0))
        chunks.append((predicted_alpha[indices] - trial["alpha"][indices]) / math.radians(90.0))
    return np.concatenate(chunks)


baseline = {}
for delay in range(4):
    baseline[str(delay)] = {
        trial["path"].stem: errors(trial, simulator.replay(trial, np.ones(4), delay))
        for trial in TRIALS
    }

fits = []
lower = np.log([0.25, 0.25, 0.20, 0.20])
upper = np.log([4.00, 4.00, 8.00, 12.00])
for delay in range(4):
    print(f"Fitting delay={delay} samples", flush=True)
    result = least_squares(
        lambda value: residual(value, delay),
        np.zeros(4),
        bounds=(lower, upper),
        max_nfev=50,
        diff_step=0.01,
        verbose=0,
    )
    scales = np.exp(result.x)
    trial_errors = {
        trial["path"].stem: errors(trial, simulator.replay(trial, scales, delay))
        for trial in TRIALS
    }
    fits.append({
        "delay_samples": delay,
        "delay_ms": delay * 10,
        "cost": float(result.cost),
        "success": bool(result.success),
        "message": result.message,
        "scales": {
            "positive_motor_gear": float(scales[0]),
            "negative_motor_gear": float(scales[1]),
            "theta_damping": float(scales[2]),
            "alpha_damping": float(scales[3]),
        },
        "trial_errors": trial_errors,
    })

best = min(fits, key=lambda item: item["cost"])
report = {
    "model": str(MODEL_PATH),
    "fit_logs": [str(path) for path in LOGS],
    "parameter_meaning": "multipliers relative to furuta_hardware_supported_v3.xml",
    "baseline_errors_by_delay": baseline,
    "candidate_fits": fits,
    "best_candidate": best,
    "status": "IDENTIFICATION CANDIDATE ONLY; retraining validation required",
}
out = ROOT / "policy_hardware_model_fit.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(best, indent=2))
print(out)
