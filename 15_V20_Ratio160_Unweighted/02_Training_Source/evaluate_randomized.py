"""Evaluate a checkpoint on fully randomized downward-start plant episodes."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch

from training_utils import build_agent, build_env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=202613000)
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="Domain-randomization strength in [0, 1] (default: 1.0)",
    )
    args = parser.parse_args()

    if not 0.0 <= args.strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = copy.deepcopy(checkpoint["config"])
    config["environment"]["domain_randomization"]["curriculum"] = [
        {"until_progress": 1.0, "strength": float(args.strength)}
    ]
    env = build_env(config, evaluation=False)
    agent = build_agent(env, config)
    agent.load_state_dict(checkpoint["agent"])
    rows = []
    for episode in range(1, args.episodes + 1):
        state, reset_info = env.reset(
            seed=args.seed + episode,
            options={"initialization_mode": "downward", "training_progress": 1.0},
        )
        terminated = truncated = False
        while not (terminated or truncated):
            action = agent.select_action(state, evaluate=True)
            state, _, terminated, truncated, info = env.step(action)
        metrics = info["episode_metrics"]
        rows.append(
            {
                "episode": episode,
                "swing_up_success": bool(metrics["swing_up_success"]),
                "swing_up_time_s": metrics["swing_up_time"],
                "stabilization_time_s": metrics["stabilization_time"],
                "balance_time_s": metrics["balance_time"],
                "theta_limit_reached": bool(terminated),
                "max_abs_theta_deg": float(np.rad2deg(metrics["max_abs_theta"])),
                "closest_approach_deg": float(
                    np.rad2deg(metrics["min_abs_alpha_error"])
                ),
                "mean_abs_requested_action": metrics["mean_abs_requested_action"],
                **reset_info["episode_dynamics"],
            }
        )

    def mean(name):
        values = [row[name] for row in rows if row[name] is not None]
        return None if not values else float(np.mean(values))

    summary = {
        "checkpoint": str(checkpoint_path),
        "episodes": len(rows),
        "domain_randomization_strength": float(args.strength),
        "swing_up_success_rate_pct": 100.0
        * sum(row["swing_up_success"] for row in rows)
        / len(rows),
        "theta_limit_activation_rate_pct": 100.0
        * sum(row["theta_limit_reached"] for row in rows)
        / len(rows),
        "swing_up_time_mean_s": mean("swing_up_time_s"),
        "stabilization_time_mean_s": mean("stabilization_time_s"),
        "balance_time_mean_s": mean("balance_time_s"),
        "max_abs_theta_mean_deg": mean("max_abs_theta_deg"),
        "max_abs_theta_max_deg": max(row["max_abs_theta_deg"] for row in rows),
        "closest_approach_mean_deg": mean("closest_approach_deg"),
        "mean_abs_requested_action": mean("mean_abs_requested_action"),
    }
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
