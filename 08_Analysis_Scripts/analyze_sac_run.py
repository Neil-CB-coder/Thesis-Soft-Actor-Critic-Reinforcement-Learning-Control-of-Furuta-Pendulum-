import csv
import json
import math
from pathlib import Path

import numpy as np


RUN = Path(r"C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation\training_runs\full_validated_v2_20260907")
EVAL = RUN / "evaluations" / "evaluation_final_step_000500000_steps.csv"


def f(row, name):
    return float(row[name])


with EVAL.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))

fields = [
    "time_s",
    "theta_deg",
    "alpha_error_deg",
    "theta_dot_rad_s",
    "alpha_dot_rad_s",
    "requested_action",
    "requested_pwm",
    "reward",
]
data = {name: np.asarray([f(row, name) for row in rows]) for name in fields}
episodes = np.asarray([int(row["episode"]) for row in rows])

positive_deadzone = 48.8 / 255.0
negative_deadzone = 58.66 / 255.0
action = data["requested_action"]
alpha_deg = data["alpha_error_deg"]
theta_deg = data["theta_deg"]
theta_dot = data["theta_dot_rad_s"]
alpha_dot = data["alpha_dot_rad_s"]

summary = {
    "rows": len(rows),
    "episodes": int(episodes.max()),
    "min_abs_alpha_error_deg": float(np.min(np.abs(alpha_deg))),
    "mean_abs_alpha_error_deg": float(np.mean(np.abs(alpha_deg))),
    "max_abs_theta_deg": float(np.max(np.abs(theta_deg))),
    "mean_abs_theta_deg": float(np.mean(np.abs(theta_deg))),
    "max_abs_theta_dot_deg_s": float(np.rad2deg(np.max(np.abs(theta_dot)))),
    "max_abs_alpha_dot_deg_s": float(np.rad2deg(np.max(np.abs(alpha_dot)))),
    "mean_action": float(np.mean(action)),
    "mean_abs_action": float(np.mean(np.abs(action))),
    "saturated_action_pct": float(100 * np.mean(np.abs(action) >= 0.95)),
    "positive_action_pct": float(100 * np.mean(action > 0)),
    "negative_action_pct": float(100 * np.mean(action < 0)),
    "deadzone_request_pct": float(
        100
        * np.mean(
            ((action >= 0) & (action <= positive_deadzone))
            | ((action < 0) & (action >= -negative_deadzone))
        )
    ),
    "upright_zone_samples": int(np.sum(np.abs(alpha_deg) <= 10)),
    "within_30_deg_samples": int(np.sum(np.abs(alpha_deg) <= 30)),
    "within_60_deg_samples": int(np.sum(np.abs(alpha_deg) <= 60)),
    "reward_mean_per_step": float(np.mean(data["reward"])),
}

per_episode = []
for episode in range(1, int(episodes.max()) + 1):
    mask = episodes == episode
    a = action[mask]
    alpha = alpha_deg[mask]
    theta = theta_deg[mask]
    signs = np.sign(a)
    sign_changes = int(np.sum(signs[1:] * signs[:-1] < 0))
    per_episode.append(
        {
            "episode": episode,
            "min_abs_alpha_deg": float(np.min(np.abs(alpha))),
            "max_abs_theta_deg": float(np.max(np.abs(theta))),
            "mean_abs_action": float(np.mean(np.abs(a))),
            "action_sign_changes": sign_changes,
            "return": float(np.sum(data["reward"][mask])),
        }
    )

summary["per_episode_min_abs_alpha_deg"] = [
    round(row["min_abs_alpha_deg"], 3) for row in per_episode
]
summary["per_episode_max_abs_theta_deg"] = [
    round(row["max_abs_theta_deg"], 3) for row in per_episode
]
summary["per_episode_action_sign_changes"] = [
    row["action_sign_changes"] for row in per_episode
]

# Reward decomposition using the active configuration.
theta_rad = np.deg2rad(theta_deg)
alpha_rad = np.deg2rad(alpha_deg)
reward_parts = {
    "upright_cos": np.cos(alpha_rad),
    "theta_penalty": -0.05 * theta_rad**2,
    "theta_dot_penalty": -0.005 * theta_dot**2,
    "alpha_dot_penalty": -0.001 * alpha_dot**2,
    "action_penalty": -0.001 * action**2,
}
summary["reward_component_means"] = {
    name: float(np.mean(values)) for name, values in reward_parts.items()
}
summary["reconstructed_reward_max_abs_error"] = float(
    np.max(np.abs(sum(reward_parts.values()) - data["reward"]))
)

print(json.dumps(summary, indent=2))
