"""Create a no-update V8 online checkpoint with protected condition replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from condition_replay import ConditionAwareReplay, FIELDS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--hardware-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulation-capacity", type=int, default=90000)
    parser.add_argument("--condition-capacity", type=int, default=7500)
    parser.add_argument("--simulation-batch-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261012)
    return parser.parse_args()


def main():
    args = parse_args()
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if source.get("format_version") != 1 or int(source["global_step"]) != 260000:
        raise ValueError("Expected the full V8 step-260000 format-1 checkpoint")
    replay = ConditionAwareReplay(
        args.simulation_capacity,
        args.condition_capacity,
        args.simulation_batch_fraction,
        args.seed,
    )

    original = source["replay_buffer"]
    original_count = len(original["rewards"])
    if original_count < args.simulation_capacity:
        raise ValueError("Source simulation replay is smaller than requested capacity")
    chooser = np.random.default_rng(args.seed + 100)
    indices = chooser.choice(original_count, size=args.simulation_capacity, replace=False)
    simulation_arrays = {
        name: np.asarray([original[name][i] for i in indices]) for name in FIELDS
    }
    replay.simulation.add_arrays(simulation_arrays)

    with np.load(args.hardware_dataset, allow_pickle=False) as archive:
        hardware = {name: archive[name] for name in archive.files}
    labels = np.unique(hardware["conditions"])
    for label in labels:
        mask = hardware["conditions"] == label
        replay.add_condition_arrays(
            str(label), {name: hardware[name][mask] for name in FIELDS}
        )

    payload = {
        "format": "furuta_v8_online_checkpoint_v1",
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "source_global_step": int(source["global_step"]),
        "source_episode": int(source["episode"]),
        "online_update_count": 0,
        "hardware_transition_count": int(len(hardware["rewards"])),
        "config": source["config"],
        "agent": source["agent"],
        "condition_replay": replay.state_dict(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(args.output)
    report = {
        "status": "PASS",
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "online_update_count": 0,
        "simulation_retained": len(replay.simulation),
        "hardware_conditions": replay.condition_counts(),
        "simulation_batch_fraction": replay.simulation_batch_fraction,
        "condition_capacity_each": replay.condition_capacity,
        "agent_unchanged": True,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

