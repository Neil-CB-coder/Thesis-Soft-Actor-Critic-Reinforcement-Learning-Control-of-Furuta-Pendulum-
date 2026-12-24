"""Evaluate a condition-aware V8 checkpoint in the original MuJoCo model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from online_update import build_agent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed-code-dir", type=Path, required=True)
    parser.add_argument("--simulation-code-dir", type=Path, required=True)
    parser.add_argument(
        "--config-override",
        type=Path,
        help="Environment/evaluation config; actor weights still come from checkpoint",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", default="downward")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")

    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "furuta_v8_online_checkpoint_v1":
        raise ValueError("Unsupported online checkpoint format")
    checkpoint_config = checkpoint["config"]
    config = (
        json.loads(args.config_override.read_text(encoding="utf-8"))
        if args.config_override is not None
        else checkpoint_config
    )

    # Load the scalar-action-buffer V8 agent before the simulation utilities.
    # The archived simulation agent used a length-one buffer and cannot directly
    # load the hardware-export-compatible online checkpoint.
    agent = build_agent(checkpoint_config, args.seed_code_dir)
    agent.load_state_dict(checkpoint["agent"])

    simulation_code_dir = args.simulation_code_dir.resolve()
    sys.path.insert(0, str(simulation_code_dir))
    from training_utils import build_env, evaluate_policy

    env = build_env(config, evaluation=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = evaluate_policy(
        agent,
        config,
        args.episodes,
        seed_base=args.seed,
        output_dir=args.output,
        label=args.label,
        initialization_mode=args.mode,
    )
    summary.update(
        {
            "checkpoint": str(checkpoint_path),
            "online_update_count": int(checkpoint.get("online_update_count", 0)),
            "critic_recalibration_update_count": int(
                checkpoint.get("critic_recalibration_update_count", 0)
            ),
            "evaluation_model": config["model"],
            "evaluation_config": (
                str(args.config_override.resolve())
                if args.config_override is not None
                else "checkpoint_config"
            ),
        }
    )
    summary_path = args.output / f"{args.label}_online_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
