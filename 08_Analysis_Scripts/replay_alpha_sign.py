import csv
import math
from pathlib import Path
import sys

ROOT = Path(r"C:\Users\Neil Christian\Documents\Codex\2026-09-03\i-w")
DEPLOY = ROOT / "stm32_deployment_staging" / "raspberry_pi_5"
LOG = Path(
    r"C:\Users\Neil Christian\Desktop\Furuta V8 Complete Package 2026-09-13"
    r"\HARDWARE_DEPLOYMENT\hardware_logs\commissioning_20260930_103712.csv"
)
sys.path.insert(0, str(DEPLOY))

import rpi5_controller_v8 as controller


actor, training_config, _ = controller.load_actor(DEPLOY / "actor_v8_step260000.npz")
with LOG.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))

same_sign = 0
different_sign = 0
abs_delta = []
print(" time  recorded  flipped")
for index, row in enumerate(rows):
    theta = float(row["theta_rad"])
    alpha = float(row["alpha_rad"])
    theta_dot = float(row["theta_dot_rad_s"])
    alpha_dot = float(row["alpha_dot_rad_s"])
    recorded = actor.select_action(
        controller.policy_observation(
            theta, alpha, theta_dot, alpha_dot, training_config
        )
    )
    flipped = actor.select_action(
        controller.policy_observation(
            theta, -alpha, theta_dot, -alpha_dot, training_config
        )
    )
    if (recorded >= 0.0) == (flipped >= 0.0):
        same_sign += 1
    else:
        different_sign += 1
    abs_delta.append(abs(recorded - flipped))
    if index % 10 == 9:
        print(f"{float(row['host_elapsed_s']):5.2f} {recorded:9.3f} {flipped:8.3f}")

print(f"samples={len(rows)}")
print(f"same_action_sign={same_sign}")
print(f"different_action_sign={different_sign}")
print(f"mean_abs_action_change={sum(abs_delta) / len(abs_delta):.6f}")
print(f"max_abs_action_change={max(abs_delta):.6f}")
