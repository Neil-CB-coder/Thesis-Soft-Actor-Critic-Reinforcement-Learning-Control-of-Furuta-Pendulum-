"""Conservative parameter line search along a successful one-step correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from run_retention_adaptation import common_env_kwargs, evaluate, tensor_state_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--direction-checkpoint", required=True)
    parser.add_argument("--v20-source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scales", default="0.5,1.0,1.5,2.0,3.0")
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    scales = [float(value) for value in args.scales.split(",")]
    if not scales or any(value <= 0.0 for value in scales):
        raise ValueError("Scales must be positive")

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    v20_source = Path(args.v20_source).resolve()
    sys.path.insert(0, str(v20_source))
    from sac_agent import SACAgent
    from furuta_env import FurutaEnv as V20Env

    source_package = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    direction_package = torch.load(args.direction_checkpoint, map_location="cpu", weights_only=False)
    config = source_package["config"]
    agent_config = config["agent"]
    agent = SACAgent(
        state_dim=7,
        action_dim=1,
        action_low=np.array([-1.0], dtype=np.float32),
        action_high=np.array([1.0], dtype=np.float32),
        hidden_dim=int(agent_config["hidden_dim"]),
        learning_rate=float(agent_config["learning_rate"]),
        gamma=float(agent_config["gamma"]),
        tau=float(agent_config["tau"]),
        alpha_learning_rate=float(agent_config["alpha_learning_rate"]),
    )
    agent.load_state_dict(source_package["agent"])
    source_actor = source_package["agent"]["actor"]
    direction_actor = direction_package["agent"]["actor"]
    kwargs = common_env_kwargs(config)
    v20_factory = lambda: V20Env.v18_observation_aware(**kwargs)
    started = time.time()
    results = []

    for scale in scales:
        interpolated = {}
        for name, source_value in source_actor.items():
            direction_value = direction_actor[name]
            if torch.is_tensor(source_value) and source_value.is_floating_point():
                interpolated[name] = source_value + scale * (direction_value - source_value)
            else:
                interpolated[name] = source_value
        agent.actor.load_state_dict(interpolated)
        result = evaluate(
            agent,
            v20_factory,
            args.episodes,
            20271124,
            "unweighted_v20",
            initialization_mode="upright",
        )
        result["scale"] = scale
        result["actor_hash"] = tensor_state_hash(agent.actor.state_dict())
        result["screen_pass"] = bool(
            result["swing_up_success_rate_pct"] >= 90.0
            and result["theta_limit_rate_pct"] <= 10.0
            and float(result["balance_time_mean_s"] or 0.0) >= 8.0
        )
        package = {
            "format": "furuta_v20_v11_targeted_line_search_candidate_v1",
            "source_retention_seed": str(Path(args.source_checkpoint).resolve()),
            "direction_checkpoint": str(Path(args.direction_checkpoint).resolve()),
            "line_search_scale": scale,
            "gate_pass": result["screen_pass"],
            "config": config,
            "agent": {**source_package["agent"], "actor": agent.actor.state_dict()},
            "condition_replay": source_package["condition_replay"],
            "screen": result,
            "deployment_status": "unweighted upright screen only; not deployable",
        }
        label = str(scale).replace(".", "p")
        checkpoint = output / f"targeted_line_scale_{label}.pt"
        torch.save(package, checkpoint)
        result["checkpoint"] = str(checkpoint)
        (output / f"screen_scale_{label}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        results.append(result)
        print(json.dumps({
            "scale": scale,
            "success_pct": result["swing_up_success_rate_pct"],
            "balance_time_mean_s": result["balance_time_mean_s"],
            "theta_limit_rate_pct": result["theta_limit_rate_pct"],
            "screen_pass": result["screen_pass"],
        }, indent=2), flush=True)

    qualified = [result for result in results if result["screen_pass"]]
    selected = max(
        qualified,
        key=lambda item: float(item["balance_time_mean_s"] or 0.0),
        default=None,
    )
    report = {
        "status": "PASS" if selected is not None else "NO_SCALE_PASSED",
        "method": "parameter line search along the one-step targeted refinement direction",
        "episodes_per_scale": args.episodes,
        "scales": scales,
        "results": results,
        "selected": selected,
        "elapsed_seconds": time.time() - started,
        "deployment_status": "not deployable until full dual-condition validation passes",
    }
    (output / "line_search_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "selected_scale": None if selected is None else selected["scale"],
        "selected_checkpoint": None if selected is None else selected["checkpoint"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
