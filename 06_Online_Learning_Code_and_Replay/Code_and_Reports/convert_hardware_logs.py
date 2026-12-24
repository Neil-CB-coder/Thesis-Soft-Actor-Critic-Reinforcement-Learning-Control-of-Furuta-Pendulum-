"""CLI for a validated V8 hardware-log to replay-dataset conversion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from v8_hardware_transitions import (
    V8Semantics,
    concatenate_episodes,
    convert_episode,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        default=[],
        help="Explicit commissioning CSV; may be repeated",
    )
    parser.add_argument("--glob", default="commissioning_*.csv")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--model-xml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assume-termination-reason",
        help="Used only when a CSV has no companion metadata JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input and args.input_dir is not None:
        raise ValueError("Use either --input or --input-dir, not both")
    if args.input:
        files = sorted({path.resolve() for path in args.input})
    elif args.input_dir is not None:
        files = sorted(args.input_dir.glob(args.glob))
    else:
        raise ValueError("One or more --input values or --input-dir is required")
    if not files:
        raise FileNotFoundError("No commissioning CSV files matched")
    semantics = V8Semantics.from_files(args.training_config, args.model_xml)
    episode_arrays = []
    summaries = []
    for path in files:
        arrays, summary = convert_episode(
            path,
            semantics,
            args.condition,
            assumed_termination_reason=args.assume_termination_reason,
        )
        episode_arrays.append(arrays)
        summaries.append(summary)
    dataset = concatenate_episodes(episode_arrays)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)

    unique_episodes = sorted(set(dataset["episodes"].tolist()))
    manifest = {
        "format": "furuta_v8_hardware_replay_v1",
        "dataset": str(args.output),
        "dataset_sha256": sha256(args.output),
        "training_config": str(args.training_config),
        "training_config_sha256": sha256(args.training_config),
        "model_xml": str(args.model_xml),
        "model_xml_sha256": sha256(args.model_xml),
        "condition": args.condition,
        "episode_count": len(unique_episodes),
        "transition_count": int(len(dataset["rewards"])),
        "state_shape": list(dataset["states"].shape),
        "action_shape": list(dataset["actions"].shape),
        "terminal_count": int(dataset["dones"].sum()),
        "terminal_surrogate_count": int(dataset["terminal_surrogates"].sum()),
        "all_finite": bool(all(item["finite"] for item in summaries)),
        "all_command_lag_checks_exact": bool(
            all(
                item["requested_to_next_applied_exact_pct"] == 100.0
                for item in summaries
                if item["requested_to_next_applied_checks"]
            )
        ),
        "observation_definition": [
            "theta / radians(155)",
            "sin(policy_alpha)",
            "cos(policy_alpha)",
            "theta_dot / radians(400 per second)",
            "policy_alpha_dot / radians(800 per second)",
        ],
        "action_definition": (
            "post-runtime-limiter normalized command_action; when the next "
            "sample proves the command was not applied, next applied PWM / 255"
        ),
        "reward_state": "next observed state, matching FurutaEnv.step",
        "legacy_terminal_policy": (
            "The final observable transition receives the safety terminal flag "
            "and penalty when the true threshold-crossing sample was not logged."
        ),
        "episodes": summaries,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

