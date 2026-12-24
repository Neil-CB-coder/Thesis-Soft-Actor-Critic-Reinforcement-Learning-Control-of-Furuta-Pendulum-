"""Generate safe SAC replay transitions around a successful CEM swing-up."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from training_utils import build_env, load_config


ROOT = Path(__file__).resolve().parent


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-successes", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=400)
    parser.add_argument("--seed", type=int, default=202609133)
    args = parser.parse_args()

    config = load_config(args.config)
    summary_path = resolve(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    segment_actions = np.asarray(summary["actions"], dtype=np.float32)
    steps_per_segment = int(summary["steps_per_segment"])
    if segment_actions.ndim != 1 or steps_per_segment <= 0:
        raise ValueError("Invalid CEM action sequence")

    rng = np.random.default_rng(args.seed)
    env = build_env(config)
    transitions = {name: [] for name in (
        "states", "actions", "rewards", "next_states", "dones", "rollout_ids"
    )}
    accepted = []
    attempted = []

    try:
        for attempt in range(args.max_attempts):
            if len(accepted) >= args.target_successes:
                break
            if attempt == 0:
                theta_deg = 0.0
                alpha_deg = 180.0
                theta_dot_deg_s = 0.0
                alpha_dot_deg_s = 0.0
                action_noise = np.zeros_like(segment_actions)
            else:
                theta_deg = float(np.clip(rng.normal(0.0, 0.5), -1.5, 1.5))
                alpha_deg = float(180.0 + np.clip(rng.normal(0.0, 0.5), -1.5, 1.5))
                theta_dot_deg_s = float(np.clip(rng.normal(0.0, 0.2), -0.6, 0.6))
                alpha_dot_deg_s = float(np.clip(rng.normal(0.0, 0.2), -0.6, 0.6))
                action_noise = rng.normal(0.0, 0.005, size=segment_actions.shape)

            env.reset(seed=args.seed + attempt, options={"initialization_mode": "downward"})
            env.data.qpos[0] = np.deg2rad(theta_deg)
            env.data.qpos[1] = np.deg2rad(alpha_deg) + np.pi
            env.data.qvel[0] = np.deg2rad(theta_dot_deg_s)
            env.data.qvel[1] = np.deg2rad(alpha_dot_deg_s)
            mujoco.mj_forward(env.model, env.data)
            state = env.get_state()
            rows = []
            reached = False
            terminated = truncated = False
            min_error_deg = 180.0
            max_theta_deg = 0.0

            for base_action, noise in zip(segment_actions, action_noise):
                action = np.array(
                    [np.clip(float(base_action + noise), -1.0, 1.0)],
                    dtype=np.float32,
                )
                for _ in range(steps_per_segment):
                    next_state, reward, terminated, truncated, info = env.step(action)
                    rows.append((
                        state.copy(), action.copy(), float(reward),
                        next_state.copy(), bool(terminated),
                    ))
                    state = next_state
                    reached = reached or bool(info["has_swung_up"])
                    min_error_deg = min(
                        min_error_deg, abs(float(np.rad2deg(info["alpha_error"])))
                    )
                    max_theta_deg = max(
                        max_theta_deg,
                        abs(float(np.rad2deg(info["physical_state"][0]))),
                    )
                    if terminated or truncated:
                        break
                if terminated or truncated:
                    break

            record = {
                "attempt": attempt,
                "reached_upright": reached,
                "terminated_at_limit": bool(terminated),
                "truncated": bool(truncated),
                "min_abs_alpha_error_deg": min_error_deg,
                "max_abs_theta_deg": max_theta_deg,
                "transitions": len(rows),
                "initial_theta_deg": theta_deg,
                "initial_alpha_deg": alpha_deg,
                "initial_theta_dot_deg_s": theta_dot_deg_s,
                "initial_alpha_dot_deg_s": alpha_dot_deg_s,
            }
            attempted.append(record)
            if reached and not terminated and len(rows) == len(segment_actions) * steps_per_segment:
                rollout_id = len(accepted)
                accepted.append(record)
                for state_row, action_row, reward, next_row, done in rows:
                    transitions["states"].append(state_row)
                    transitions["actions"].append(action_row)
                    transitions["rewards"].append(reward)
                    transitions["next_states"].append(next_row)
                    transitions["dones"].append(done)
                    transitions["rollout_ids"].append(rollout_id)
    finally:
        env.close()

    if len(accepted) < args.target_successes:
        raise RuntimeError(
            f"Only {len(accepted)} safe successful rollouts in {len(attempted)} attempts"
        )

    output_path = resolve(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        states=np.asarray(transitions["states"], dtype=np.float32),
        actions=np.asarray(transitions["actions"], dtype=np.float32),
        rewards=np.asarray(transitions["rewards"], dtype=np.float32),
        next_states=np.asarray(transitions["next_states"], dtype=np.float32),
        dones=np.asarray(transitions["dones"], dtype=np.bool_),
        rollout_ids=np.asarray(transitions["rollout_ids"], dtype=np.int32),
    )
    metadata = {
        "dataset": str(output_path),
        "source_summary": str(summary_path),
        "seed": args.seed,
        "attempts": len(attempted),
        "accepted_rollouts": len(accepted),
        "transitions": len(transitions["states"]),
        "acceptance_rule": "reached upright, no theta-limit termination, complete sequence",
        "accepted": accepted,
        "all_attempts": attempted,
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "dataset": str(output_path),
        "attempts": len(attempted),
        "accepted_rollouts": len(accepted),
        "transitions": len(transitions["states"]),
        "worst_accepted_closest_approach_deg": max(
            row["min_abs_alpha_error_deg"] for row in accepted
        ),
        "max_accepted_theta_deg": max(row["max_abs_theta_deg"] for row in accepted),
    }, indent=2))


if __name__ == "__main__":
    main()
