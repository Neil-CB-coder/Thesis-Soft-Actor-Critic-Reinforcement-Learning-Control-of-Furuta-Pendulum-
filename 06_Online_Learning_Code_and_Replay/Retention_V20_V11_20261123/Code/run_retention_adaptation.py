"""Conservative offline SAC adaptation with protected V20/V11 retention.

This script never overwrites the source V20 or V11 checkpoints.  It starts from
the seven-state V11 policy, warms the critics on the protected replay mixture,
and then permits sparse, strongly anchored actor updates.  Every candidate is
evaluated on both the nominal/unweighted and payload/weighted MuJoCo plants.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from condition_replay import ConditionAwareReplay


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tensor_state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        if not torch.is_tensor(value):
            continue
        array = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest().upper()


def append_csv(path: Path, row: dict) -> None:
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def common_env_kwargs(config: dict) -> dict:
    env = config["environment"]
    return {
        "max_episode_time": float(env["episode_time_s"]),
        "theta_limit": np.deg2rad(float(env["theta_limit_deg"])),
        "reward_weights": env["reward_weights"],
        "theta_limit_penalty": float(env["theta_limit_penalty"]),
        "theta_guard": np.deg2rad(float(env["theta_guard_deg"])),
        "theta_guard_penalty_weight": float(env["theta_guard_penalty_weight"]),
        "theta_velocity_scale": np.deg2rad(float(env["theta_velocity_scale_deg_s"])),
        "alpha_velocity_scale": np.deg2rad(float(env["alpha_velocity_scale_deg_s"])),
        "observation_theta_scale": np.deg2rad(float(env["observation_theta_scale_deg"])),
        "initialization": env["initialization"],
        "domain_randomization": None,
        "command_delay_steps": 2,
        "command_queue_observation_steps": 2,
        "capture_angle": np.deg2rad(float(env["capture_angle_deg"])),
        "stable_theta_limit": np.deg2rad(float(env["stable_theta_limit_deg"])),
        "stable_theta_dot": np.deg2rad(float(env["stable_theta_dot_deg_s"])),
    }


def evaluate(
    agent,
    env_factory,
    episodes: int,
    seed_base: int,
    condition: str,
    initialization_mode: str = "downward",
):
    rows = []
    for episode in range(1, episodes + 1):
        env = env_factory()
        state, _ = env.reset(
            seed=seed_base + episode,
            options={"initialization_mode": initialization_mode},
        )
        if tuple(state.shape) != (7,):
            raise ValueError(f"{condition} environment emitted {state.shape}, expected (7,)")
        terminated = truncated = False
        steps = 0
        total_reward = 0.0
        last_info = None
        while not (terminated or truncated):
            action = agent.select_action(state, evaluate=True)
            state, reward, terminated, truncated, last_info = env.step(action)
            total_reward += float(reward)
            steps += 1
        metrics = last_info["episode_metrics"]
        rows.append(
            {
                "episode": episode,
                "steps": steps,
                "swing_up_success": bool(metrics["swing_up_success"]),
                "swing_up_time_s": metrics["swing_up_time"],
                "stabilization_time_s": metrics["stabilization_time"],
                "balance_time_s": float(metrics["balance_time"]),
                "theta_limit_reached": bool(last_info["theta_limit_reached"]),
                "max_abs_theta_deg": float(np.rad2deg(metrics["max_abs_theta"])),
                "cumulative_reward": total_reward,
            }
        )
        env.close()

    def finite_mean(key):
        values = [row[key] for row in rows if row[key] is not None]
        return None if not values else float(np.mean(values))

    return {
        "condition": condition,
        "initialization_mode": initialization_mode,
        "episodes": episodes,
        "swing_up_success_rate_pct": 100.0 * sum(r["swing_up_success"] for r in rows) / episodes,
        "swing_up_time_mean_s": finite_mean("swing_up_time_s"),
        "stabilization_time_mean_s": finite_mean("stabilization_time_s"),
        "balance_time_mean_s": finite_mean("balance_time_s"),
        "theta_limit_rate_pct": 100.0 * sum(r["theta_limit_reached"] for r in rows) / episodes,
        "max_abs_theta_mean_deg": finite_mean("max_abs_theta_deg"),
        "cumulative_reward_mean": finite_mean("cumulative_reward"),
        "episodes_detail": rows,
    }


def actor_anchor_mse(agent, replay: ConditionAwareReplay, count: int = 4096) -> float:
    states = replay.sample(count)[0]
    tensor = torch.as_tensor(states, dtype=torch.float32, device=agent.device)
    with torch.no_grad():
        _, _, current = agent.actor.sample(tensor)
        _, _, anchor = agent.actor_anchor.sample(tensor)
    return float(torch.mean((current - anchor) ** 2).item())


def gate_candidate(baseline: dict, candidate: dict) -> tuple[bool, list[str]]:
    reasons = []
    for condition in ("unweighted_v20", "weighted_v11"):
        base = baseline[condition]
        cand = candidate[condition]
        if cand["swing_up_success_rate_pct"] + 20.0 < base["swing_up_success_rate_pct"]:
            reasons.append(f"{condition}: swing-up success regressed by more than 20 points")
        if cand["theta_limit_rate_pct"] > base["theta_limit_rate_pct"] + 20.0:
            reasons.append(f"{condition}: theta-limit rate increased by more than 20 points")
        base_balance = float(base["balance_time_mean_s"] or 0.0)
        cand_balance = float(cand["balance_time_mean_s"] or 0.0)
        if base_balance >= 0.5 and cand_balance < 0.8 * base_balance:
            reasons.append(f"{condition}: balance time fell below 80% of baseline")
    if candidate["actor_anchor_mse"] > 1.0e-4:
        reasons.append("actor drift exceeded the 1e-4 anchor-MSE ceiling")
    return not reasons, reasons


def rank_key(candidate: dict):
    conditions = (candidate["unweighted_v20"], candidate["weighted_v11"])
    worst_success = min(value["swing_up_success_rate_pct"] for value in conditions)
    mean_success = np.mean([value["swing_up_success_rate_pct"] for value in conditions])
    mean_balance = np.mean([float(value["balance_time_mean_s"] or 0.0) for value in conditions])
    mean_limits = np.mean([value["theta_limit_rate_pct"] for value in conditions])
    return (worst_success, mean_success, mean_balance, -mean_limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-checkpoint", required=True)
    parser.add_argument("--v20-source", required=True)
    parser.add_argument("--v11-source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--critic-warmup-updates", type=int, default=2000)
    parser.add_argument("--adaptation-updates", type=int, default=2000)
    parser.add_argument("--actor-update-interval", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()

    for name in ("critic_warmup_updates", "adaptation_updates", "actor_update_interval", "eval_interval", "eval_episodes", "batch_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    v20_source = Path(args.v20_source).resolve()
    v11_source = Path(args.v11_source).resolve()
    sys.path.insert(0, str(v20_source))
    from sac_agent import SACAgent
    from furuta_env import FurutaEnv as V20Env
    v11_env_module = load_module("retention_v11_furuta_env", v11_source / "furuta_env.py")
    V11Env = v11_env_module.FurutaEnv

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    package = torch.load(args.seed_checkpoint, map_location="cpu", weights_only=False)
    config = package["config"]
    replay = ConditionAwareReplay.from_state_dict(package["condition_replay"])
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
        actor_anchor_max_mse=1.0e-4,
    )
    agent.load_state_dict(package["agent"])
    for group in agent.actor_optimizer.param_groups:
        group["lr"] = 2e-7
    for optimizer in (agent.critic_1_optimizer, agent.critic_2_optimizer):
        for group in optimizer.param_groups:
            group["lr"] = 1e-4
    for group in agent.alpha_optimizer.param_groups:
        group["lr"] = 5e-5
    agent.set_actor_anchor()
    source_actor_hash = tensor_state_hash(agent.actor.state_dict())

    kwargs = common_env_kwargs(config)
    v20_factory = lambda: V20Env.v18_observation_aware(**kwargs)
    # Rebuild the compact V11 asset layout inside this run.  Its archived XML
    # still references ../meshes, while the archived Source folder intentionally
    # omitted duplicate STL files.
    asset_root = output / "simulation_assets"
    asset_models = asset_root / "models"
    asset_meshes = asset_root / "meshes"
    asset_models.mkdir(parents=True, exist_ok=True)
    asset_meshes.mkdir(parents=True, exist_ok=True)
    v11_xml = asset_models / "furuta_hardware_supported_v3_payload_50g_r250mm_fitted.xml"
    v11_map = asset_models / "furuta_hardware_supported_v3_actuator_map.json"
    shutil.copy2(
        v11_source / "furuta_hardware_supported_v3_payload_50g_r250mm_fitted.xml",
        v11_xml,
    )
    shutil.copy2(v11_source / "furuta_hardware_supported_v3_actuator_map.json", v11_map)
    for mesh_name in ("Furuta_Base.stl", "Furuta_RotArm.stl", "Furuta_Pendulum.stl"):
        shutil.copy2(v20_source / "meshes" / mesh_name, asset_meshes / mesh_name)
    v11_factory = lambda: V11Env(
        xml_path=v11_xml,
        actuator_map_path=v11_map,
        **kwargs,
    )
    seed_base = args.seed + 1_000_000

    def dual_evaluation(label: str, actor_updates: int):
        record = {
            "label": label,
            "actor_updates": actor_updates,
            "actor_hash": tensor_state_hash(agent.actor.state_dict()),
            "actor_anchor_mse": actor_anchor_mse(agent, replay),
            "unweighted_v20": evaluate(agent, v20_factory, args.eval_episodes, seed_base, "unweighted_v20"),
            "weighted_v11": evaluate(agent, v11_factory, args.eval_episodes, seed_base, "weighted_v11"),
        }
        (output / f"evaluation_{label}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps({
            "label": label,
            "actor_updates": actor_updates,
            "actor_anchor_mse": record["actor_anchor_mse"],
            "unweighted_success_pct": record["unweighted_v20"]["swing_up_success_rate_pct"],
            "weighted_success_pct": record["weighted_v11"]["swing_up_success_rate_pct"],
            "unweighted_balance_s": record["unweighted_v20"]["balance_time_mean_s"],
            "weighted_balance_s": record["weighted_v11"]["balance_time_mean_s"],
        }, indent=2), flush=True)
        return record

    started = time.time()
    baseline = dual_evaluation("baseline_u000000", 0)
    (output / "baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    loss_path = output / "adaptation_losses.csv"
    warmup_actor_hash = source_actor_hash
    for update in range(1, args.critic_warmup_updates + 1):
        losses = agent.update(replay, args.batch_size, update_actor=False)
        if update % 100 == 0 or update == 1:
            append_csv(loss_path, {"phase": "critic_warmup", "update": update, **losses})
    if tensor_state_hash(agent.actor.state_dict()) != warmup_actor_hash:
        raise AssertionError("Actor changed during critic-only warm-up")

    candidates = []
    actor_update_count = 0
    for update in range(1, args.adaptation_updates + 1):
        update_actor = update % args.actor_update_interval == 0
        losses = agent.update(replay, args.batch_size, update_actor=update_actor)
        actor_update_count += int(update_actor)
        if update % 100 == 0 or update == 1:
            append_csv(loss_path, {"phase": "anchored_adaptation", "update": update, **losses})
        if update % args.eval_interval == 0 or update == args.adaptation_updates:
            label = f"candidate_u{update:06d}_a{actor_update_count:04d}"
            evaluation = dual_evaluation(label, actor_update_count)
            passed, reasons = gate_candidate(baseline, evaluation)
            evaluation["retention_gate_pass"] = passed
            evaluation["retention_gate_reasons"] = reasons
            checkpoint_path = output / f"{label}.pt"
            candidate_package = {
                "format": "furuta_v20_v11_offline_retention_candidate_v1",
                "source_retention_seed": str(Path(args.seed_checkpoint).resolve()),
                "source_actor_sha256": source_actor_hash,
                "critic_warmup_updates": args.critic_warmup_updates,
                "adaptation_updates": update,
                "actor_update_count": actor_update_count,
                "actor_update_interval": args.actor_update_interval,
                "retention_gate_pass": passed,
                "retention_gate_reasons": reasons,
                "deployment_status": "simulation candidate only; hardware deployment prohibited until separately approved",
                "config": config,
                "agent": agent.state_dict(),
                "condition_replay": replay.state_dict(),
                "evaluation": evaluation,
            }
            torch.save(candidate_package, checkpoint_path)
            evaluation["checkpoint"] = str(checkpoint_path)
            (output / f"evaluation_{label}.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
            candidates.append(evaluation)

    qualified = [candidate for candidate in candidates if candidate["retention_gate_pass"]]
    selected = max(qualified, key=rank_key) if qualified else None
    report = {
        "status": "PASS" if selected is not None else "NO_CANDIDATE_PROMOTED",
        "method": "critic warm-up followed by sparse policy-anchored offline SAC updates",
        "source_actor_sha256": source_actor_hash,
        "critic_warmup_updates": args.critic_warmup_updates,
        "adaptation_updates": args.adaptation_updates,
        "actor_update_interval": args.actor_update_interval,
        "actor_update_count": actor_update_count,
        "batch_size": args.batch_size,
        "replay_mix": {
            "simulation_fraction": replay.simulation_batch_fraction,
            "condition_weights": replay.condition_sampling_weights,
            "simulation_count": len(replay.simulation),
            "condition_counts": replay.condition_counts(),
        },
        "baseline": baseline,
        "candidate_count": len(candidates),
        "qualified_candidate_count": len(qualified),
        "selected_candidate": selected,
        "elapsed_seconds": time.time() - started,
        "deployment_status": "not deployable; deterministic simulation gate only",
    }
    (output / "adaptation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "qualified_candidate_count": len(qualified),
        "selected_checkpoint": None if selected is None else selected["checkpoint"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
