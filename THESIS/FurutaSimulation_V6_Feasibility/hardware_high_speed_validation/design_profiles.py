"""Predict bounded high-speed identification pulses with the frozen model."""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from furuta_env import FurutaEnv


PROFILES = {
    "P120": (120, 0.12),
    "N120": (-120, 0.12),
    "P160": (160, 0.10),
    "N160": (-160, 0.10),
    "P200": (200, 0.08),
    "N200": (-200, 0.08),
}
ONSET = 0.75
DURATION = 4.0
INITIALIZATION = {
    "theta_deg": [0.0, 0.0],
    "theta_dot_deg_s": [0.0, 0.0],
    "alpha_dot_deg_s": [0.0, 0.0],
    "alpha_ranges_deg": {"downward": [180.0, 180.0]},
    "curriculum": [{"until_progress": 1.0, "probabilities": {"downward": 1.0}}],
}


def simulate(name, pwm, pulse_duration):
    env = FurutaEnv.validated(
        max_episode_time=DURATION,
        theta_limit=np.deg2rad(30.0),
        initialization=INITIALIZATION,
    )
    env.reset(seed=1, options={"initialization_mode": "downward"})
    rows = []
    terminated = truncated = False
    while not (terminated or truncated):
        t = float(env.data.time)
        command = pwm if ONSET <= t < ONSET + pulse_duration else 0
        _, _, terminated, truncated, info = env.step(
            np.array([command / 255.0], dtype=np.float32)
        )
        theta, alpha, theta_dot, alpha_dot = (
            float(v) for v in info["physical_state"]
        )
        rows.append({
            "time_s": info["time"],
            "theta_deg": math.degrees(theta),
            "alpha_deg": math.degrees(alpha),
            "theta_dot_deg_s": math.degrees(theta_dot),
            "alpha_dot_deg_s": math.degrees(alpha_dot),
            "pwm": command,
        })
    env.close()
    summary = {
        "profile": name,
        "pwm": pwm,
        "pulse_duration_s": pulse_duration,
        "predicted_max_abs_theta_deg": max(abs(r["theta_deg"]) for r in rows),
        "predicted_peak_abs_theta_dot_deg_s": max(abs(r["theta_dot_deg_s"]) for r in rows),
        "predicted_peak_abs_alpha_dot_deg_s": max(abs(r["alpha_dot_deg_s"]) for r in rows),
        "predicted_theta_limit_reached": bool(terminated),
    }
    with (ROOT / "design" / f"{name}_predicted.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main():
    summaries = [simulate(name, *profile) for name, profile in PROFILES.items()]
    (ROOT / "design" / "profile_predictions.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
