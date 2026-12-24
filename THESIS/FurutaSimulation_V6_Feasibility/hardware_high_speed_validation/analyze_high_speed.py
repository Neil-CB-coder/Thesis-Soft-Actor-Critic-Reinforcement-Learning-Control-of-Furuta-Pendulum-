"""Fit high-speed torque/damping scale factors after staged trials exist."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import delay_sweep as common


def load_trials():
    trials = []
    for path in sorted((ROOT / "data").glob("*/trial.csv")):
        metadata_path = path.parent / "metadata.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete":
            continue
        trials.append((path, common.load(path)))
    if len(trials) < 2:
        raise ValueError("Collect at least two complete opposite-direction profiles first")
    return trials


def simulate(measured, scales):
    from optimize_feasibility import make_env

    duration = float(measured[-1, 0]) + 0.02
    env = make_env(duration, scales)
    env.reset(seed=1, options={"initialization_mode": "downward"})
    env.data.qpos[0] = measured[0, 1]
    env.data.qpos[1] = measured[0, 2] + np.pi
    env.data.qvel[:] = measured[0, 3:5]
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    predicted = []
    times = np.arange(0.0, measured[-1, 0], env.control_dt)
    inputs = np.interp(times, measured[:, 0], measured[:, 5])
    for action in inputs:
        _, _, terminated, truncated, info = env.step(
            np.array([action], dtype=np.float32)
        )
        predicted.append(info["physical_state"].copy())
        if terminated or truncated:
            break
    env.close()
    times = times[:len(predicted)] + env.control_dt
    return times, np.asarray(predicted)


def residual(log_scales, trials):
    values = np.exp(log_scales)
    scales = {
        "motor_torque": float(values[0]),
        "theta_damping": float(values[1]),
        "alpha_damping": float(values[2]),
        "theta_stiffness": 1.0,
    }
    pieces = []
    normalizers = np.deg2rad([5.0, 5.0, 30.0, 50.0])
    for _, measured in trials:
        times, predicted = simulate(measured, scales)
        target = np.column_stack(
            [np.interp(times, measured[:, 0], measured[:, column])
             for column in range(1, 5)]
        )
        difference = predicted - target
        # Simulated alpha is wrapped to [-pi, pi], while encoder alpha is
        # unwrapped about +pi at the downward position. Compare them modulo
        # one revolution so +180 and -180 degrees are the same angle.
        difference[:, 1] = np.arctan2(
            np.sin(difference[:, 1]), np.cos(difference[:, 1])
        )
        pieces.append((difference / normalizers).ravel() / np.sqrt(len(target)))
    return np.concatenate(pieces)


def score(values, trials):
    error = residual(np.log(np.asarray(values, dtype=float)), trials)
    return float(0.5 * np.dot(error, error))


def main():
    trials = load_trials()
    lower = np.array([0.5, 0.4, 0.3])
    upper = np.array([1.8, 1.8, 1.8])
    axes = (
        np.linspace(0.75, 1.35, 5),
        np.linspace(0.55, 1.45, 5),
        np.linspace(0.45, 1.45, 5),
    )
    evaluated = 0
    best_values = np.ones(3)
    best_cost = float("inf")
    for values in product(*axes):
        candidate_cost = score(values, trials)
        evaluated += 1
        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_values = np.asarray(values, dtype=float)

    # Deterministic local grid refinement avoids a SciPy dependency while
    # remaining reproducible and sufficient for this three-parameter check.
    radii = np.array([0.15, 0.20, 0.25])
    for refinement in range(3):
        local_axes = [
            np.linspace(
                max(lower[index], best_values[index] - radii[index]),
                min(upper[index], best_values[index] + radii[index]),
                5,
            )
            for index in range(3)
        ]
        for values in product(*local_axes):
            candidate_cost = score(values, trials)
            evaluated += 1
            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best_values = np.asarray(values, dtype=float)
        radii *= 0.5
        print(
            f"refinement={refinement + 1} cost={best_cost:.6g} "
            f"scales={best_values.tolist()}",
            flush=True,
        )

    at_bound = bool(
        np.any(np.isclose(best_values, lower))
        or np.any(np.isclose(best_values, upper))
    )
    result = {
        "status": "diagnostic_fit_only",
        "trial_files": [str(path) for path, _ in trials],
        "motor_torque_scale": float(best_values[0]),
        "theta_damping_scale": float(best_values[1]),
        "alpha_damping_scale": float(best_values[2]),
        "cost": best_cost,
        "evaluations": evaluated,
        "success": bool(np.isfinite(best_cost)),
        "at_bound": at_bound,
        "note": "Revalidation is required before replacing the frozen XML.",
    }
    (ROOT / "high_speed_fit_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
