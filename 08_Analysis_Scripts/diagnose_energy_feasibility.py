import math
import sys
from pathlib import Path

import numpy as np


PROJECT = Path(r"C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation_V5_Diagnostic")
sys.path.insert(0, str(PROJECT))

from furuta_env import FurutaEnv


INITIALIZATION = {
    "theta_deg": [0.0, 0.0],
    "theta_dot_deg_s": [0.0, 0.0],
    "alpha_dot_deg_s": [0.0, 0.0],
    "alpha_ranges_deg": {"downward": [180.0, 180.0]},
    "curriculum": [
        {"until_progress": 1.0, "probabilities": {"downward": 1.0}}
    ],
}


def rollout(k_energy, k_theta, k_theta_dot, direction, law):
    env = FurutaEnv.validated(
        max_episode_time=10.0,
        theta_limit=np.deg2rad(155.0),
        theta_limit_penalty=750.0,
        theta_guard=np.deg2rad(130.0),
        theta_guard_penalty_weight=3.0,
        initialization=INITIALIZATION,
    )
    env.reset(seed=1, options={"initialization_mode": "downward"})
    min_error = 180.0
    max_theta = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        theta, alpha, theta_dot, alpha_dot = env.get_physical_state()
        omega = math.sqrt(9.81 / 0.147)
        energy = math.cos(alpha) + 0.5 * (alpha_dot / omega) ** 2
        phase = alpha_dot * math.cos(alpha)
        if env.data.time < 0.12:
            pump = 1.0
        elif law == "bang":
            pump = math.copysign(1.0, phase) if abs(phase) > 1e-8 else 1.0
        else:
            pump = math.tanh(phase / omega)
        action = direction * k_energy * (1.0 - energy) * pump
        action -= k_theta * theta + k_theta_dot * theta_dot
        action = float(np.clip(action, -1.0, 1.0))
        _, _, terminated, truncated, info = env.step(
            np.array([action], dtype=np.float32)
        )
        error = abs(math.degrees(info["alpha_error"]))
        min_error = min(min_error, error)
        max_theta = max(max_theta, abs(math.degrees(float(info["physical_state"][0]))))
    env.close()
    return min_error, max_theta, terminated


def main():
    rows = []
    for law in ("bang", "smooth"):
        for direction in (-1.0, 1.0):
            for k_energy in (0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5):
                for k_theta in (0.0, 0.05, 0.1, 0.2, 0.4):
                    for k_theta_dot in (0.0, 0.01, 0.03, 0.06, 0.12):
                        result = rollout(
                            k_energy, k_theta, k_theta_dot, direction, law
                        )
                        rows.append(
                            (
                                result[0], result[1], law, direction,
                                k_energy, k_theta, k_theta_dot, result[2],
                            )
                        )
    safe = [row for row in rows if row[1] < 155.0]
    safe.sort(key=lambda row: (row[0], row[1]))
    print("best_safe_energy_trials")
    for row in safe[:25]:
        print(
            "min_alpha_error_deg={:.3f} max_theta_deg={:.3f} law={} "
            "direction={:.0f} k_energy={:.3f} k_theta={:.3f} "
            "k_theta_dot={:.3f} terminated={}".format(*row)
        )
    print(f"safe_reached_upright={sum(row[0] <= 10.0 for row in safe)} / {len(safe)}")


if __name__ == "__main__":
    main()
