"""Evaluate upright-only command smoothing for the exported V8 actor."""

import importlib.util
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")
PACKAGE = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13")
DEPLOY = ROOT / "stm32_deployment_staging" / "raspberry_pi_5"
sys.path.insert(0, str(PACKAGE))

from furuta_env import FurutaEnv


spec = importlib.util.spec_from_file_location("controller", DEPLOY / "rpi5_controller_v8.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)

config = json.loads(
    (PACKAGE / "training_runs" / "v8_cem_seeded_20260913" / "config.json").read_text(
        encoding="utf-8"
    )
)
agent, _, _ = controller.load_actor(DEPLOY / "actor_v8_step260000.npz")


def build_env():
    env_cfg = config["environment"]
    return FurutaEnv.hardware_supported(
        max_episode_time=float(env_cfg["episode_time_s"]),
        theta_limit=np.deg2rad(float(env_cfg["theta_limit_deg"])),
        reward_weights=env_cfg["reward_weights"],
        theta_limit_penalty=float(env_cfg["theta_limit_penalty"]),
        theta_guard=np.deg2rad(float(env_cfg["theta_guard_deg"])),
        theta_guard_penalty_weight=float(env_cfg["theta_guard_penalty_weight"]),
        theta_velocity_scale=np.deg2rad(float(env_cfg["theta_velocity_scale_deg_s"])),
        alpha_velocity_scale=np.deg2rad(float(env_cfg["alpha_velocity_scale_deg_s"])),
        initialization=env_cfg["initialization"],
    )


class CommandTransform:
    def __init__(self, kind, value=0.0):
        self.kind = kind
        self.value = float(value)
        self.previous = 0.0
        self.capture = False

    def apply(self, raw_action, alpha):
        abs_alpha_deg = abs(math.degrees(alpha))
        if not self.capture and abs_alpha_deg <= 10.0:
            self.capture = True
        elif self.capture and abs_alpha_deg >= 30.0:
            self.capture = False

        raw_action = float(raw_action)
        if not self.capture or self.kind == "baseline":
            command = raw_action
        elif self.kind == "slew":
            command = float(
                np.clip(raw_action, self.previous - self.value, self.previous + self.value)
            )
        elif self.kind == "ema":
            dt = 0.01
            gain = dt / (self.value + dt)
            command = self.previous + gain * (raw_action - self.previous)
        else:
            raise ValueError(self.kind)
        self.previous = float(np.clip(command, -1.0, 1.0))
        return self.previous


def sign_changes(values):
    signs = [1 if value > 0 else -1 for value in values if value != 0]
    return sum(a != b for a, b in zip(signs, signs[1:]))


def evaluate_candidate(kind, value=0.0, episodes=10):
    episode_metrics = []
    seed_base = int(config["seed"]) + 1_000_000 + 260_000
    for episode in range(1, episodes + 1):
        env = build_env()
        state, _ = env.reset(
            seed=seed_base + episode,
            options={"initialization_mode": "downward"},
        )
        transform = CommandTransform(kind, value)
        commands = []
        terminated = truncated = False
        info = None
        while not (terminated or truncated):
            raw_action = agent.select_action(state)
            alpha = float(env.get_physical_state()[1])
            command = transform.apply(raw_action, alpha)
            state, _, terminated, truncated, info = env.step(
                np.asarray([command], dtype=np.float32)
            )
            commands.append(command)
        metrics = info["episode_metrics"]
        episode_metrics.append(
            {
                "swing_up_success": bool(metrics["swing_up_success"]),
                "swing_up_time_s": metrics["swing_up_time"],
                "stabilization_time_s": metrics["stabilization_time"],
                "balance_time_s": metrics["balance_time"],
                "max_abs_theta_deg": math.degrees(metrics["max_abs_theta"]),
                "theta_limit_reached": bool(info["theta_limit_reached"]),
                "stable_at_end": bool(info["is_stable"]),
                "sign_changes": sign_changes(commands),
                "mean_abs_command": float(np.mean(np.abs(commands))),
            }
        )
        env.close()

    def mean_present(name):
        values = [row[name] for row in episode_metrics if row[name] is not None]
        return float(np.mean(values)) if values else None

    return {
        "episodes": episodes,
        "swing_up_success_rate_pct": 100.0 * sum(r["swing_up_success"] for r in episode_metrics) / episodes,
        "stable_at_end_rate_pct": 100.0 * sum(r["stable_at_end"] for r in episode_metrics) / episodes,
        "theta_limit_failures": sum(r["theta_limit_reached"] for r in episode_metrics),
        "swing_up_time_mean_s": mean_present("swing_up_time_s"),
        "stabilization_time_mean_s": mean_present("stabilization_time_s"),
        "balance_time_mean_s": mean_present("balance_time_s"),
        "max_abs_theta_mean_deg": mean_present("max_abs_theta_deg"),
        "max_abs_theta_max_deg": max(r["max_abs_theta_deg"] for r in episode_metrics),
        "pwm_sign_changes_mean": mean_present("sign_changes"),
        "mean_abs_command": mean_present("mean_abs_command"),
    }


candidates = {
    "baseline": ("baseline", 0.0),
    "capture_slew_0.40": ("slew", 0.40),
    "capture_slew_0.25": ("slew", 0.25),
    "capture_slew_0.15": ("slew", 0.15),
    "capture_slew_0.10": ("slew", 0.10),
    "capture_ema_20ms": ("ema", 0.020),
    "capture_ema_40ms": ("ema", 0.040),
    "capture_ema_60ms": ("ema", 0.060),
}

results = {}
for label, (kind, value) in candidates.items():
    print(f"Evaluating {label}...", flush=True)
    results[label] = evaluate_candidate(kind, value)

hardware_log = PACKAGE / "HARDWARE_DEPLOYMENT" / "hardware_logs" / "commissioning_20260930_111747.csv"
with hardware_log.open(newline="", encoding="utf-8") as stream:
    hardware_rows = list(csv.DictReader(stream))

hardware_replay = {}
for label, (kind, value) in candidates.items():
    transform = CommandTransform(kind, value)
    commands = []
    for row in hardware_rows:
        commands.append(
            transform.apply(float(row["policy_action"]), float(row["alpha_rad"]))
        )
    deltas = np.abs(np.diff(commands))
    hardware_replay[label] = {
        "sign_changes": sign_changes(commands),
        "mean_abs_command": float(np.mean(np.abs(commands))),
        "mean_abs_step_change": float(np.mean(deltas)),
        "p95_abs_step_change": float(np.percentile(deltas, 95)),
        "max_abs_step_change": float(np.max(deltas)),
    }

out = ROOT / "capture_smoothing_simulation_summary.json"
combined = {"simulation": results, "stage4_trace_replay": hardware_replay}
out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
print(json.dumps(combined, indent=2))
print(out)
