"""Compare critic checkpoints on one deterministic stratified replay batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from condition_replay import ConditionAwareReplay


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-replay-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--seed-code-dir", type=Path, required=True)
    parser.add_argument("--simulation-count", type=int, default=64)
    parser.add_argument("--nominal-count", type=int, default=96)
    parser.add_argument("--payload-count", type=int, default=96)
    parser.add_argument(
        "--condition-count",
        action="append",
        default=[],
        metavar="NAME=COUNT",
        help="Explicit deterministic count for a replay condition; may be repeated",
    )
    parser.add_argument("--seed", type=int, default=20261025)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def build_agent(config: dict, seed_code_dir: Path):
    sys.path.insert(0, str(seed_code_dir.resolve()))
    from sac_agent import SACAgent

    settings = config["agent"]
    return SACAgent(
        state_dim=5,
        action_dim=1,
        action_low=-1.0,
        action_high=1.0,
        hidden_dim=int(settings["hidden_dim"]),
        learning_rate=float(settings["learning_rate"]),
        gamma=float(settings["gamma"]),
        tau=float(settings["tau"]),
        alpha_learning_rate=float(settings["alpha_learning_rate"]),
    )


def evenly_spaced(bucket, count: int):
    if count <= 0:
        raise ValueError("Stratum counts must be positive")
    size = len(bucket)
    if size < count:
        raise ValueError(f"Replay stratum has {size} transitions; {count} requested")
    indices = np.linspace(0, size - 1, count, dtype=np.int64)
    return tuple(
        np.asarray([bucket.data[name][index] for index in indices], dtype=np.float32)
        for name in ("states", "actions", "rewards", "next_states", "dones")
    )


def concatenate(parts):
    return tuple(np.concatenate(items, axis=0) for items in zip(*parts))


def main():
    args = parse_args()
    replay_checkpoint = torch.load(
        args.evaluation_replay_checkpoint, map_location="cpu", weights_only=False
    )
    replay = ConditionAwareReplay.from_state_dict(replay_checkpoint["condition_replay"])
    if args.condition_count:
        condition_counts = {}
        for item in args.condition_count:
            name, separator, raw_count = item.partition("=")
            if not separator or not name:
                raise ValueError(
                    f"Invalid --condition-count {item!r}; expected NAME=COUNT"
                )
            if name in condition_counts:
                raise ValueError(f"Duplicate condition count: {name}")
            condition_counts[name] = int(raw_count)
    else:
        condition_counts = {
            "nominal_no_payload": args.nominal_count,
            "payload_50g_r250mm": args.payload_count,
        }
    parts = [evenly_spaced(replay.simulation, args.simulation_count)]
    for name, count in condition_counts.items():
        parts.append(evenly_spaced(replay.conditions[name], count))
    arrays = concatenate(parts)
    results = []
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        agent = build_agent(checkpoint["config"], args.seed_code_dir)
        agent.load_state_dict(checkpoint["agent"])
        states, actions, rewards, next_states, dones = (
            torch.as_tensor(array, dtype=torch.float32, device=agent.device)
            for array in arrays
        )
        rewards = rewards.unsqueeze(1)
        dones = dones.unsqueeze(1)
        torch.manual_seed(args.seed)
        with torch.no_grad():
            next_actions, next_log_probs, _ = agent.actor.sample(next_states)
            target_q = torch.minimum(
                agent.target_critic_1(next_states, next_actions),
                agent.target_critic_2(next_states, next_actions),
            )
            target_q = rewards + agent.gamma * (1.0 - dones) * (
                target_q - agent.alpha.detach() * next_log_probs
            )
            mse_1 = float(F.mse_loss(agent.critic_1(states, actions), target_q).item())
            mse_2 = float(F.mse_loss(agent.critic_2(states, actions), target_q).item())
        results.append(
            {
                "checkpoint": str(path.resolve()),
                "critic_recalibration_update_count": int(
                    checkpoint.get("critic_recalibration_update_count", 0)
                ),
                "critic_1_td_mse": mse_1,
                "critic_2_td_mse": mse_2,
                "mean_twin_td_mse": 0.5 * (mse_1 + mse_2),
            }
        )

    selected = min(results, key=lambda item: item["mean_twin_td_mse"])
    report = {
        "status": "PASS",
        "method": "Identical evenly spaced replay batch and identical target-action RNG seed for every checkpoint.",
        "evaluation_replay_checkpoint": str(args.evaluation_replay_checkpoint.resolve()),
        "batch_composition": {
            "simulation": args.simulation_count,
            **condition_counts,
            "total": int(args.simulation_count + sum(condition_counts.values())),
        },
        "torch_seed": args.seed,
        "results": results,
        "selected_lowest_mean_twin_td_mse": selected,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
