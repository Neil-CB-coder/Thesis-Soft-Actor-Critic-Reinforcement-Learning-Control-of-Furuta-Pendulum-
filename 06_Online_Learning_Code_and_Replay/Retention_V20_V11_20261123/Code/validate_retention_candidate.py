"""Expanded deterministic qualification of a V20/V11 retention candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from run_retention_adaptation import common_env_kwargs, evaluate, load_module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--v20-source", required=True)
    parser.add_argument("--v11-source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--downward-episodes", type=int, default=20)
    parser.add_argument("--upright-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()
    if args.downward_episodes <= 0 or args.upright_episodes <= 0:
        raise ValueError("Episode counts must be positive")

    checkpoint_path = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    v20_source = Path(args.v20_source).resolve()
    v11_source = Path(args.v11_source).resolve()
    sys.path.insert(0, str(v20_source))
    from sac_agent import SACAgent
    from furuta_env import FurutaEnv as V20Env

    v11_module = load_module("validation_v11_furuta_env", v11_source / "furuta_env.py")
    V11Env = v11_module.FurutaEnv
    package = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    supported_formats = {
        "furuta_v20_v11_offline_retention_candidate_v1",
        "furuta_v11_retention_checkpoint_v1",
        "furuta_v20_v11_targeted_upright_candidate_v1",
    }
    if package.get("format") not in supported_formats:
        raise ValueError(f"Unsupported validation checkpoint format: {package.get('format')}")
    gate_value = (
        package.get("gate_pass")
        if package.get("format") == "furuta_v20_v11_targeted_upright_candidate_v1"
        else package.get("retention_gate_pass", True)
    )
    if not gate_value:
        raise ValueError("Candidate did not pass the original retention gate")
    config = package["config"]
    agent_config = config["agent"]
    agent = SACAgent(
        state_dim=7,
        action_dim=1,
        action_low=np.array([-1.0], dtype=np.float32),
        action_high=np.array([1.0], dtype=np.float32),
        hidden_dim=int(agent_config["hidden_dim"]),
        learning_rate=float(agent_config["learning_rate"]),
        actor_learning_rate=2e-7,
        critic_learning_rate=1e-4,
        alpha_learning_rate=5e-5,
        gamma=float(agent_config["gamma"]),
        tau=float(agent_config["tau"]),
        actor_q_scale=20.0,
        actor_sac_weight=0.004,
        actor_anchor_upright_weight=10.0,
        actor_anchor_swing_weight=200.0,
        actor_anchor_upright_angle_deg=30.0,
        actor_anchor_max_mse=1e-4,
    )
    agent.load_state_dict(package["agent"])
    agent.actor.eval()

    assets = output / "simulation_assets"
    models = assets / "models"
    meshes = assets / "meshes"
    models.mkdir(parents=True, exist_ok=True)
    meshes.mkdir(parents=True, exist_ok=True)
    v11_xml = models / "furuta_hardware_supported_v3_payload_50g_r250mm_fitted.xml"
    v11_map = models / "furuta_hardware_supported_v3_actuator_map.json"
    shutil.copy2(v11_source / v11_xml.name, v11_xml)
    shutil.copy2(v11_source / v11_map.name, v11_map)
    for mesh in ("Furuta_Base.stl", "Furuta_RotArm.stl", "Furuta_Pendulum.stl"):
        shutil.copy2(v20_source / "meshes" / mesh, meshes / mesh)

    kwargs = common_env_kwargs(config)
    v20_factory = lambda: V20Env.v18_observation_aware(**kwargs)
    v11_factory = lambda: V11Env(
        xml_path=v11_xml,
        actuator_map_path=v11_map,
        **kwargs,
    )
    conditions = {
        "unweighted_v20": v20_factory,
        "weighted_v11": v11_factory,
    }
    modes = {
        "downward": args.downward_episodes,
        "upright": args.upright_episodes,
    }
    started = time.time()
    evaluations = {}
    for condition_index, (condition, factory) in enumerate(conditions.items()):
        evaluations[condition] = {}
        for mode_index, (mode, episodes) in enumerate(modes.items()):
            seed_base = args.seed + condition_index * 100_000 + mode_index * 10_000
            result = evaluate(
                agent,
                factory,
                episodes,
                seed_base,
                condition,
                initialization_mode=mode,
            )
            evaluations[condition][mode] = result
            (output / f"{condition}_{mode}.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
            print(json.dumps({
                "condition": condition,
                "mode": mode,
                "episodes": episodes,
                "swing_up_success_rate_pct": result["swing_up_success_rate_pct"],
                "balance_time_mean_s": result["balance_time_mean_s"],
                "theta_limit_rate_pct": result["theta_limit_rate_pct"],
            }, indent=2), flush=True)

    failures = []
    for condition in conditions:
        down = evaluations[condition]["downward"]
        upright = evaluations[condition]["upright"]
        if down["swing_up_success_rate_pct"] < 90.0:
            failures.append(f"{condition}: downward swing-up success below 90%")
        if down["theta_limit_rate_pct"] > 10.0:
            failures.append(f"{condition}: downward theta-limit rate above 10%")
        if upright["swing_up_success_rate_pct"] < 90.0:
            failures.append(f"{condition}: upright retention success below 90%")
        if upright["theta_limit_rate_pct"] > 10.0:
            failures.append(f"{condition}: upright theta-limit rate above 10%")
        if float(upright["balance_time_mean_s"] or 0.0) < 8.0:
            failures.append(f"{condition}: upright mean balance below 8 seconds")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_format": package["format"],
        "validation_type": "deterministic fixed-seed dual-condition qualification",
        "training_updates_during_validation": 0,
        "downward_episodes_per_condition": args.downward_episodes,
        "upright_episodes_per_condition": args.upright_episodes,
        "total_episodes": 2 * (args.downward_episodes + args.upright_episodes),
        "qualification_thresholds": {
            "downward_success_min_pct": 90.0,
            "upright_success_min_pct": 90.0,
            "theta_limit_max_pct": 10.0,
            "upright_balance_time_min_s": 8.0,
        },
        "failures": failures,
        "evaluations": evaluations,
        "elapsed_seconds": time.time() - started,
        "hardware_status": "not tested; simulation validation only",
    }
    (output / "deterministic_validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "status": report["status"],
        "failures": failures,
        "total_episodes": report["total_episodes"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2), flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
