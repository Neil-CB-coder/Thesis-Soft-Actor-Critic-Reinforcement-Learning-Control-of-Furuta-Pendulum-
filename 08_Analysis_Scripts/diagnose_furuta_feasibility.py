import math
import sys
from pathlib import Path

import numpy as np


PROJECT = Path(r"C:\Users\Neil Christian\Desktop\Thesis\FurutaSimulation")
sys.path.insert(0, str(PROJECT))

from furuta_env import FurutaEnv


def rollout(amplitude, frequency_hz, phase, bias=0.0, duration=10.0):
    env = FurutaEnv.validated(
        max_episode_time=duration,
        theta_limit=np.deg2rad(155.0),
        theta_limit_penalty=750.0,
        theta_guard=np.deg2rad(130.0),
        theta_guard_penalty_weight=2.0,
        initialization={
            "theta_deg": [0.0, 0.0],
            "theta_dot_deg_s": [0.0, 0.0],
            "alpha_dot_deg_s": [0.0, 0.0],
            "alpha_ranges_deg": {"downward": [180.0, 180.0]},
            "curriculum": [
                {"until_progress": 1.0, "probabilities": {"downward": 1.0}}
            ],
        },
    )
    state, _ = env.reset(seed=1, options={"initialization_mode": "downward"})
    min_error = 180.0
    max_theta = 0.0
    reached = False
    terminated = truncated = False
    while not (terminated or truncated):
        t = env.data.time
        action = bias + amplitude * math.sin(2.0 * math.pi * frequency_hz * t + phase)
        state, _, terminated, truncated, info = env.step(
            np.array([np.clip(action, -1.0, 1.0)], dtype=np.float32)
        )
        error = abs(math.degrees(info["alpha_error"]))
        min_error = min(min_error, error)
        max_theta = max(max_theta, abs(math.degrees(float(state[0]))))
        reached = reached or error <= 10.0
    env.close()
    return min_error, max_theta, reached, terminated


def main():
    results = []
    amplitudes = np.linspace(0.35, 1.0, 7)
    frequencies = np.linspace(0.25, 3.0, 34)
    phases = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    for amplitude in amplitudes:
        for frequency in frequencies:
            for phase in phases:
                result = rollout(float(amplitude), float(frequency), float(phase))
                results.append((result[0], result[1], amplitude, frequency, phase, result[2], result[3]))
    safe = [row for row in results if row[1] < 155.0]
    safe.sort(key=lambda row: (row[0], row[1]))
    print("best_safe_sinusoidal_trials")
    for row in safe[:20]:
        print(
            "min_alpha_error_deg={:.3f} max_theta_deg={:.3f} amplitude={:.3f} "
            "frequency_hz={:.3f} phase_rad={:.3f} reached={} terminated={}".format(*row)
        )
    print(f"safe_reached_upright={sum(row[5] for row in safe)} / {len(safe)}")


if __name__ == "__main__":
    main()
