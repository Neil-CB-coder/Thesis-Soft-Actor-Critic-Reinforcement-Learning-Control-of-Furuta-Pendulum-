"""Constrained open-loop feasibility search for the validated Furuta model.

This is a diagnostic, not a controller for hardware.  It uses CEM to search a
low-dimensional sequence of piecewise-constant normalized PWM commands.
Model parameters may be scaled in memory for sensitivity analysis; the frozen
XML on disk is never changed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from furuta_env import FurutaEnv


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DOWNWARD_INITIALIZATION = {
    "theta_deg": [0.0, 0.0],
    "theta_dot_deg_s": [0.0, 0.0],
    "alpha_dot_deg_s": [0.0, 0.0],
    "alpha_ranges_deg": {"downward": [180.0, 180.0]},
    "curriculum": [
        {"until_progress": 1.0, "probabilities": {"downward": 1.0}}
    ],
}


def make_env(duration: float, scales: dict[str, float]) -> FurutaEnv:
    env = FurutaEnv.validated(
        max_episode_time=duration,
        theta_limit=np.deg2rad(155.0),
        theta_limit_penalty=750.0,
        theta_guard=np.deg2rad(130.0),
        theta_guard_penalty_weight=3.0,
        initialization=DOWNWARD_INITIALIZATION,
    )
    theta_joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "theta")
    alpha_joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "alpha")
    theta_dof = int(env.model.jnt_dofadr[theta_joint])
    alpha_dof = int(env.model.jnt_dofadr[alpha_joint])
    env.model.dof_damping[theta_dof] *= scales["theta_damping"]
    env.model.dof_damping[alpha_dof] *= scales["alpha_damping"]
    env.model.jnt_stiffness[theta_joint] *= scales["theta_stiffness"]
    env.model.actuator_gear[env.positive_motor_id, 0] *= scales["motor_torque"]
    env.model.actuator_gear[env.negative_motor_id, 0] *= scales["motor_torque"]
    return env


def rollout(env: FurutaEnv, actions: np.ndarray, steps_per_segment: int,
            record: bool = False):
    env.reset(seed=1, options={"initialization_mode": "downward"})
    min_error = math.pi
    max_theta = 0.0
    mean_action = 0.0
    count = 0
    reached = False
    terminated = truncated = False
    trace = []
    for action in actions:
        for _ in range(steps_per_segment):
            _, _, terminated, truncated, info = env.step(
                np.array([action], dtype=np.float32)
            )
            theta, alpha, theta_dot, alpha_dot = (
                float(v) for v in info["physical_state"]
            )
            error = abs(float(info["alpha_error"]))
            min_error = min(min_error, error)
            max_theta = max(max_theta, abs(theta))
            mean_action += abs(float(action))
            count += 1
            reached = reached or error <= np.deg2rad(10.0)
            if record:
                trace.append({
                    "time_s": float(info["time"]),
                    "theta_deg": math.degrees(theta),
                    "alpha_error_deg": math.degrees(float(info["alpha_error"])),
                    "theta_dot_deg_s": math.degrees(theta_dot),
                    "alpha_dot_deg_s": math.degrees(alpha_dot),
                    "action": float(action),
                    "requested_pwm": float(info["requested_pwm"]),
                })
            if terminated or truncated:
                break
        if terminated or truncated:
            break

    # Continuous objective gives CEM useful ranking before any candidate
    # reaches the top.  Safety violations dominate all progress terms.
    normalized_error = min_error / math.pi
    guard_ratio = max(0.0, (max_theta - np.deg2rad(110.0)) / np.deg2rad(45.0))
    objective = normalized_error + 0.08 * guard_ratio**2
    objective += 0.005 * (mean_action / max(count, 1))
    if terminated:
        objective += 5.0
    return {
        "objective": float(objective),
        "closest_approach_deg": math.degrees(min_error),
        "max_abs_theta_deg": math.degrees(max_theta),
        "mean_abs_action": mean_action / max(count, 1),
        "reached_upright": bool(reached),
        "terminated_at_limit": bool(terminated),
        "trace": trace,
    }


def cem_search(scales: dict[str, float], seed: int, duration: float,
               segment_time: float, population: int, iterations: int,
               initial_actions: np.ndarray | None = None):
    env = make_env(duration, scales)
    steps_per_segment = max(1, round(segment_time / env.control_dt))
    segments = math.ceil(duration / (steps_per_segment * env.control_dt))
    rng = np.random.default_rng(seed)
    if initial_actions is None:
        mean = np.zeros(segments, dtype=np.float64)
        std = np.full(segments, 0.85, dtype=np.float64)
    else:
        if initial_actions.shape != (segments,):
            # Preserve the piecewise-constant waveform when changing the
            # segment resolution instead of smoothing its switching edges.
            old_indices = np.floor(
                np.arange(segments) * initial_actions.size / segments
            ).astype(int)
            old_indices = np.minimum(old_indices, initial_actions.size - 1)
            initial_actions = initial_actions[old_indices]
        mean = np.clip(initial_actions.astype(np.float64), -1.0, 1.0)
        std = np.full(segments, 0.40, dtype=np.float64)
    elite_count = max(6, population // 8)
    best_actions = mean.copy()
    best_result = rollout(env, best_actions, steps_per_segment)
    history = []

    for iteration in range(1, iterations + 1):
        candidates = np.clip(
            rng.normal(mean, std, size=(population, segments)), -1.0, 1.0
        )
        # Preserve extreme coherent candidates in every generation.
        candidates[0] = np.where(np.arange(segments) % 2 == 0, 1.0, -1.0)
        candidates[1] = -candidates[0]
        candidates[2] = mean
        scored = [rollout(env, row, steps_per_segment) for row in candidates]
        objectives = np.array([item["objective"] for item in scored])
        elite_indices = np.argsort(objectives)[:elite_count]
        elites = candidates[elite_indices]
        elite_mean = elites.mean(axis=0)
        elite_std = elites.std(axis=0)
        mean = 0.25 * mean + 0.75 * elite_mean
        std = np.maximum(0.06, 0.25 * std + 0.75 * elite_std)
        index = int(np.argmin(objectives))
        if scored[index]["objective"] < best_result["objective"]:
            best_result = scored[index]
            best_actions = candidates[index].copy()
        history.append({
            "iteration": iteration,
            "best_objective": best_result["objective"],
            "closest_approach_deg": best_result["closest_approach_deg"],
            "max_abs_theta_deg": best_result["max_abs_theta_deg"],
            "reached_upright": best_result["reached_upright"],
        })
        print(
            f"iteration={iteration:02d} objective={best_result['objective']:.5f} "
            f"closest={best_result['closest_approach_deg']:.3f}deg "
            f"max_theta={best_result['max_abs_theta_deg']:.3f}deg "
            f"reached={best_result['reached_upright']}",
            flush=True,
        )
        if best_result["reached_upright"] and iteration >= 4:
            break

    final_result = rollout(env, best_actions, steps_per_segment, record=True)
    env.close()
    return best_actions, final_result, history, steps_per_segment


def write_outputs(label: str, scales: dict[str, float], actions: np.ndarray,
                  result: dict, history: list[dict], steps_per_segment: int,
                  segment_time: float):
    RESULTS.mkdir(parents=True, exist_ok=True)
    trace = result.pop("trace")
    summary = {
        "label": label,
        "parameter_scales": scales,
        "segment_time_requested_s": segment_time,
        "steps_per_segment": steps_per_segment,
        "actions": actions.tolist(),
        **result,
    }
    (RESULTS / f"{label}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for suffix, rows in (("history", history), ("trace", trace)):
        path = RESULTS / f"{label}_{suffix}.csv"
        if rows:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--segment-time", type=float, default=0.25)
    parser.add_argument("--population", type=int, default=96)
    parser.add_argument("--iterations", type=int, default=18)
    parser.add_argument("--theta-damping", type=float, default=1.0)
    parser.add_argument("--alpha-damping", type=float, default=1.0)
    parser.add_argument("--theta-stiffness", type=float, default=1.0)
    parser.add_argument("--motor-torque", type=float, default=1.0)
    parser.add_argument(
        "--initial-summary",
        help="JSON summary whose action sequence initializes the CEM mean",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    scales = {
        "theta_damping": args.theta_damping,
        "alpha_damping": args.alpha_damping,
        "theta_stiffness": args.theta_stiffness,
        "motor_torque": args.motor_torque,
    }
    initial_actions = None
    if args.initial_summary:
        initial_payload = json.loads(
            Path(args.initial_summary).read_text(encoding="utf-8")
        )
        initial_actions = np.asarray(initial_payload["actions"], dtype=np.float64)
    actions, result, history, steps_per_segment = cem_search(
        scales, args.seed, args.duration, args.segment_time,
        args.population, args.iterations, initial_actions,
    )
    summary = write_outputs(
        args.label, scales, actions, result, history,
        steps_per_segment, args.segment_time,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
