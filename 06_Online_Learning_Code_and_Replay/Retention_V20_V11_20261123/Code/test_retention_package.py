"""Audit the retained hardware dataset and no-update condition replay seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from condition_replay import ConditionAwareReplay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.dataset, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    required = {"states", "actions", "rewards", "next_states", "dones", "conditions", "episodes"}
    missing = sorted(required - set(arrays))
    if missing:
        raise ValueError(f"Dataset missing arrays: {missing}")
    count = len(arrays["rewards"])
    if arrays["states"].shape != (count, 7) or arrays["next_states"].shape != (count, 7):
        raise ValueError("Dataset state shape is not homogeneous seven-state replay")
    if arrays["actions"].shape != (count, 1):
        raise ValueError("Dataset action shape is invalid")
    labels, label_counts = np.unique(arrays["conditions"], return_counts=True)
    conditions = {str(name): int(value) for name, value in zip(labels, label_counts)}
    if set(conditions) != {"unweighted_v20", "weighted_v11"}:
        raise ValueError(f"Unexpected conditions: {conditions}")
    if len(np.unique(arrays["episodes"])) != 20:
        raise ValueError("Expected 20 distinct hardware episodes")
    if not all(np.isfinite(arrays[name]).all() for name in ("states", "actions", "rewards", "next_states")):
        raise ValueError("Dataset contains non-finite values")
    if np.max(np.abs(arrays["actions"])) > 1.0 + 1e-6:
        raise ValueError("Action outside [-1, 1]")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "furuta_v11_retention_checkpoint_v1":
        raise ValueError("Unexpected retention checkpoint format")
    if int(checkpoint.get("retention_update_count", -1)) != 0:
        raise ValueError("Retention seed must not contain learning updates")
    replay = ConditionAwareReplay.from_state_dict(checkpoint["condition_replay"])
    if replay.condition_counts() != conditions:
        raise ValueError("Checkpoint condition counts do not match the dataset")
    if len(replay.simulation) != 90000:
        raise ValueError("Expected 90,000 retained simulation transitions")
    for _ in range(100):
        states, actions, rewards, next_states, dones = replay.sample(256)
        if states.shape != (256, 7) or next_states.shape != (256, 7):
            raise ValueError("Sample state shape failed")
        if actions.shape != (256, 1) or rewards.shape != (256,) or dones.shape != (256,):
            raise ValueError("Sample field shape failed")
    result = {
        "status": "PASS",
        "dataset_transition_count": count,
        "dataset_episode_count": 20,
        "condition_counts": conditions,
        "state_dimension": 7,
        "simulation_retained": len(replay.simulation),
        "sampling_batches_checked": 100,
        "retention_update_count": 0,
        "actor_and_critic_update_executed": False,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
