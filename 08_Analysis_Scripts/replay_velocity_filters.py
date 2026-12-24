import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")
DEPLOY = ROOT / "stm32_deployment_staging" / "raspberry_pi_5"
LOG = Path(r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13\HARDWARE_DEPLOYMENT\hardware_logs\commissioning_20260930_111747.csv")

spec = importlib.util.spec_from_file_location("controller", DEPLOY / "rpi5_controller_v8.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)

agent, training_config, _ = controller.load_actor(DEPLOY / "actor_v8_step260000.npz")
with LOG.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))


def sign_changes(values):
    signs = [1 if value > 0 else -1 for value in values if value != 0]
    return sum(a != b for a, b in zip(signs, signs[1:]))


results = {}
logged_actions = [float(row["policy_action"]) for row in rows]
results["logged_15hz"] = {
    "mean_abs_action": float(np.mean(np.abs(logged_actions))),
    "sign_changes": sign_changes(logged_actions),
}

for cutoff in (2.0, 3.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0):
    estimator = controller.VelocityEstimator(cutoff)
    actions = []
    theta_velocities = []
    alpha_velocities = []
    for row in rows:
        theta = float(row["theta_rad"])
        alpha = float(row["alpha_rad"])
        theta_dot, alpha_dot = estimator.update(int(row["device_us"]), theta, alpha)
        observation = controller.policy_observation(
            theta,
            alpha,
            theta_dot,
            alpha_dot,
            training_config,
        )
        actions.append(agent.select_action(observation))
        theta_velocities.append(theta_dot)
        alpha_velocities.append(alpha_dot)
    results[f"replayed_{cutoff:g}hz"] = {
        "mean_abs_action": float(np.mean(np.abs(actions))),
        "sign_changes": sign_changes(actions),
        "action_rmse_vs_logged": float(np.sqrt(np.mean((np.asarray(actions) - np.asarray(logged_actions)) ** 2))),
        "max_abs_theta_dot_deg_s": float(np.degrees(np.max(np.abs(theta_velocities)))),
        "max_abs_alpha_dot_deg_s": float(np.degrees(np.max(np.abs(alpha_velocities)))),
    }

(ROOT / "stage4_velocity_filter_replay.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8"
)
print(json.dumps(results, indent=2))
