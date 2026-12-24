"""Validate the isolated V9 hardware-recalibrated SAC setup."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training_utils import build_agent, build_env, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sac_v9_hardware_recalibrated.json")
    parser.add_argument("--actor-checkpoint", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    env_a = build_env(config)
    env_b = build_env(config)
    state_a, info_a = env_a.reset(seed=123)
    state_b, info_b = env_b.reset(seed=123)
    if not np.array_equal(state_a, state_b):
        raise AssertionError("Seeded reset state is not reproducible")
    if info_a["episode_dynamics"] != info_b["episode_dynamics"]:
        raise AssertionError("Seeded domain randomization is not reproducible")

    _, info_c = env_b.reset(seed=124)
    if info_a["episode_dynamics"] == info_c["episode_dynamics"]:
        raise AssertionError("Different seeds did not vary episode dynamics")

    eval_env = build_env(config, evaluation=True)
    eval_env.reset(seed=125)
    requested = [0.7, -0.4, 0.2, 0.0]
    applied = []
    for value in requested:
        _, _, terminated, truncated, info = eval_env.step(
            np.asarray([value], dtype=np.float32)
        )
        if terminated or truncated:
            raise AssertionError("Validation episode ended unexpectedly")
        applied.append(info["applied_action"])
    expected = [0.0, 0.0, requested[0], requested[1]]
    if not np.allclose(applied, expected):
        raise AssertionError(f"Delay mismatch: got {applied}, expected {expected}")

    agent = build_agent(eval_env, config)
    checkpoint = torch.load(
        args.actor_checkpoint, map_location=agent.device, weights_only=False
    )
    agent.actor.load_state_dict(checkpoint["agent"]["actor"])
    action = agent.select_action(state_a, evaluate=True)
    if action.shape != (1,) or not np.isfinite(action).all():
        raise AssertionError(f"Invalid actor output: {action}")

    result = {
        "status": "PASS",
        "model": config["model"],
        "observation_shape": list(state_a.shape),
        "action_shape": list(action.shape),
        "training_seed_123_dynamics": info_a["episode_dynamics"],
        "training_seed_124_dynamics": info_c["episode_dynamics"],
        "evaluation_dynamics": eval_env.episode_dynamics,
        "delay_requested": requested,
        "delay_applied": applied,
        "source_checkpoint_step": int(checkpoint.get("global_step", -1)),
        "deterministic_actor_action": float(action[0]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

