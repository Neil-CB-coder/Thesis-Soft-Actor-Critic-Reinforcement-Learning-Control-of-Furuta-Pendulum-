"""Evaluate a saved SAC checkpoint over proposal-aligned deterministic trials."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from training_utils import ROOT, build_agent, build_env, evaluate_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", default="downward")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    env = build_env(config)
    agent = build_agent(env, config)
    agent.load_state_dict(checkpoint["agent"])
    episodes = int(args.episodes or config["training"]["eval_episodes"])
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output) if args.output else checkpoint_path.parent.parent / "manual_evaluations"
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed if args.seed is not None else config["seed"] + 3_000_000)
    summary = evaluate_policy(
        agent,
        config,
        episodes,
        seed_base=seed,
        output_dir=output_dir,
        label=timestamp,
        initialization_mode=args.mode,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
