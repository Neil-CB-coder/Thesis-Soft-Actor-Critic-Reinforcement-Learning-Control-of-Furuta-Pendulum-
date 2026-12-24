"""Create a no-update V11 checkpoint with protected V20/V11 replay conditions."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import random

import numpy as np
import torch

from condition_replay import ConditionAwareReplay, FIELDS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def object_sha256(value) -> str:
    stream = io.BytesIO()
    torch.save(value, stream)
    return hashlib.sha256(stream.getvalue()).hexdigest().upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--hardware-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulation-capacity", type=int, default=90000)
    parser.add_argument("--condition-capacity", type=int, default=12000)
    parser.add_argument("--simulation-batch-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if source.get("format_version") != 1 or int(source["global_step"]) != 240000:
        raise ValueError("Expected the full V11 step-240000 format-1 checkpoint")
    original = source["replay_buffer"]
    original_states = np.asarray(original["states"])
    if original_states.ndim != 2 or original_states.shape[1] != 7:
        raise ValueError("V11 source replay must contain seven-state observations")
    if len(original_states) < args.simulation_capacity:
        raise ValueError("V11 source replay is smaller than the requested subset")

    replay = ConditionAwareReplay(
        args.simulation_capacity,
        args.condition_capacity,
        args.simulation_batch_fraction,
        args.seed,
    )
    chooser = np.random.default_rng(args.seed + 100)
    indices = chooser.choice(
        len(original_states), size=args.simulation_capacity, replace=False
    )
    replay.simulation.add_arrays(
        {name: np.asarray(original[name])[indices] for name in FIELDS}
    )

    with np.load(args.hardware_dataset, allow_pickle=False) as archive:
        missing = [name for name in (*FIELDS, "conditions") if name not in archive.files]
        if missing:
            raise ValueError(f"Hardware dataset is missing: {missing}")
        hardware = {name: archive[name] for name in (*FIELDS, "conditions")}
    if hardware["states"].shape[1:] != (7,) or hardware["next_states"].shape[1:] != (7,):
        raise ValueError("Hardware replay must use the seven-state retention schema")
    for label in np.unique(hardware["conditions"]):
        mask = hardware["conditions"] == label
        replay.add_condition_arrays(
            str(label), {name: hardware[name][mask] for name in FIELDS}
        )
    replay.configure_condition_sampling_weights(
        {"unweighted_v20": 0.5, "weighted_v11": 0.5}
    )

    for _ in range(100):
        sample = replay.sample(256)
        expected_shapes = ((256, 7), (256, 1), (256,), (256, 7), (256,))
        if tuple(value.shape for value in sample) != expected_shapes:
            raise ValueError("Replay sampling shape check failed")
        if not all(np.isfinite(np.asarray(value, dtype=float)).all() for value in sample):
            raise ValueError("Replay sampling produced non-finite values")

    source_agent_hash = object_sha256(source["agent"])
    payload = {
        "format": "furuta_v11_retention_checkpoint_v1",
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "source_global_step": int(source["global_step"]),
        "source_episode": int(source["episode"]),
        "retention_update_count": 0,
        "hardware_transition_count": int(len(hardware["rewards"])),
        "config": source["config"],
        "agent": source["agent"],
        "condition_replay": replay.state_dict(),
        "hardware_dataset": {
            "path": str(args.hardware_dataset.resolve()),
            "sha256": sha256(args.hardware_dataset),
        },
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if object_sha256(payload["agent"]) != source_agent_hash:
        raise ValueError("Agent changed while creating the no-update seed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(args.output)

    report = {
        "status": "PASS",
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
        "format": payload["format"],
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_sha256": payload["source_checkpoint_sha256"],
        "source_global_step": payload["source_global_step"],
        "retention_update_count": 0,
        "agent_unchanged": True,
        "agent_state_sha256": source_agent_hash,
        "simulation_retained": len(replay.simulation),
        "hardware_conditions": replay.condition_counts(),
        "hardware_transition_count": payload["hardware_transition_count"],
        "simulation_batch_fraction": replay.simulation_batch_fraction,
        "condition_sampling_weights": replay.condition_sampling_weights,
        "expected_batch_composition_256": {
            "v11_simulation": 128,
            "unweighted_v20": 64,
            "weighted_v11": 64,
        },
        "sampling_audit_batches": 100,
        "sampling_shape_and_finite_check": "PASS",
        "promotion_status": "retention seed only; no actor or critic update; not deployable",
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
