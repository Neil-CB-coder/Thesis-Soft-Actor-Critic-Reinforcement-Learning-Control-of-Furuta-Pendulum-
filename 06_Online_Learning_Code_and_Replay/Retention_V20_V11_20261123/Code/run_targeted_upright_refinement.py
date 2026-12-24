"""Target unweighted upright holding while explicitly retaining weighted behavior."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from condition_replay import ConditionAwareReplay
from run_retention_adaptation import (
    common_env_kwargs,
    evaluate,
    load_module,
    tensor_state_hash,
)


def deterministic_action(actor, states):
    mean, _ = actor.forward(states)
    return torch.tanh(mean) * actor.action_scale + actor.action_bias


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-checkpoint", required=True)
    parser.add_argument("--hardware-dataset", required=True)
    parser.add_argument("--v20-source", required=True)
    parser.add_argument("--v11-source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--checkpoints", default="10,25,50,100,200")
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    checkpoints = sorted({int(value) for value in args.checkpoints.split(",")})
    if not checkpoints or checkpoints[-1] > args.steps or checkpoints[0] <= 0:
        raise ValueError("Checkpoints must be positive and no greater than --steps")

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    v20_source = Path(args.v20_source).resolve()
    v11_source = Path(args.v11_source).resolve()
    sys.path.insert(0, str(v20_source))
    from sac_agent import SACAgent
    from furuta_env import FurutaEnv as V20Env
    v11_module = load_module("targeted_v11_furuta_env", v11_source / "furuta_env.py")
    V11Env = v11_module.FurutaEnv

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    source_package = torch.load(args.seed_checkpoint, map_location="cpu", weights_only=False)
    config = source_package["config"]
    agent_config = config["agent"]
    agent = SACAgent(
        state_dim=7,
        action_dim=1,
        action_low=np.array([-1.0], dtype=np.float32),
        action_high=np.array([1.0], dtype=np.float32),
        hidden_dim=int(agent_config["hidden_dim"]),
        learning_rate=float(agent_config["learning_rate"]),
        actor_learning_rate=args.learning_rate,
        critic_learning_rate=1e-4,
        alpha_learning_rate=5e-5,
        gamma=float(agent_config["gamma"]),
        tau=float(agent_config["tau"]),
    )
    agent.load_state_dict(source_package["agent"])
    source_actor = copy.deepcopy(agent.actor).to(agent.device).eval()
    source_actor.requires_grad_(False)
    source_actor_hash = tensor_state_hash(source_actor.state_dict())
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.learning_rate)

    replay = ConditionAwareReplay.from_state_dict(source_package["condition_replay"])
    hardware = np.load(args.hardware_dataset)
    states = hardware["states"].astype(np.float32)
    actions = hardware["actions"].astype(np.float32)
    conditions = hardware["conditions"].astype(str)
    alpha_error = np.abs(np.arctan2(states[:, 1], states[:, 2]))
    unweighted_upright = np.flatnonzero(
        (conditions == "unweighted_v20") & (alpha_error <= np.deg2rad(30.0))
    )
    weighted = np.flatnonzero(conditions == "weighted_v11")
    if len(unweighted_upright) < 256 or len(weighted) < 256:
        raise ValueError("Insufficient condition data for targeted refinement")

    # A fixed probe makes the source-policy drift measurement comparable across
    # checkpoints and includes all three protected replay groups.
    probe_u = rng.choice(unweighted_upright, size=2048, replace=False)
    probe_w = rng.choice(weighted, size=1024, replace=False)
    probe_s = replay.simulation.sample(1024, rng)[0]
    probe = np.concatenate((states[probe_u], states[probe_w], probe_s), axis=0)
    probe_tensor = torch.as_tensor(probe, dtype=torch.float32, device=agent.device)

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
    v11_factory = lambda: V11Env(xml_path=v11_xml, actuator_map_path=v11_map, **kwargs)

    def drift_mse():
        with torch.no_grad():
            current = deterministic_action(agent.actor, probe_tensor)
            reference = deterministic_action(source_actor, probe_tensor)
        return float(F.mse_loss(current, reference).item())

    def screen(label, step):
        result = {
            "label": label,
            "distillation_steps": step,
            "actor_hash": tensor_state_hash(agent.actor.state_dict()),
            "actor_source_mse": drift_mse(),
            "unweighted_downward": evaluate(
                agent, v20_factory, args.eval_episodes, 20261124, "unweighted_v20", "downward"
            ),
            "unweighted_upright": evaluate(
                agent, v20_factory, args.eval_episodes, 20271124, "unweighted_v20", "upright"
            ),
            "weighted_downward": evaluate(
                agent, v11_factory, args.eval_episodes, 20361124, "weighted_v11", "downward"
            ),
            "weighted_upright": evaluate(
                agent, v11_factory, args.eval_episodes, 20371124, "weighted_v11", "upright"
            ),
        }
        result["gate_pass"] = bool(
            result["actor_source_mse"] <= 1e-4
            and all(result[name]["swing_up_success_rate_pct"] >= 90.0 for name in (
                "unweighted_downward", "unweighted_upright", "weighted_downward", "weighted_upright"
            ))
            and all(result[name]["theta_limit_rate_pct"] <= 10.0 for name in (
                "unweighted_downward", "unweighted_upright", "weighted_downward", "weighted_upright"
            ))
            and float(result["unweighted_upright"]["balance_time_mean_s"] or 0.0) >= 8.0
            and float(result["weighted_upright"]["balance_time_mean_s"] or 0.0) >= 8.0
        )
        (output / f"screen_{label}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({
            "label": label,
            "actor_source_mse": result["actor_source_mse"],
            "unweighted_downward_balance_s": result["unweighted_downward"]["balance_time_mean_s"],
            "unweighted_upright_balance_s": result["unweighted_upright"]["balance_time_mean_s"],
            "weighted_downward_balance_s": result["weighted_downward"]["balance_time_mean_s"],
            "weighted_upright_balance_s": result["weighted_upright"]["balance_time_mean_s"],
            "gate_pass": result["gate_pass"],
        }, indent=2), flush=True)
        return result

    started = time.time()
    history = []
    for step in range(1, args.steps + 1):
        iu = rng.choice(unweighted_upright, size=128, replace=False)
        iw = rng.choice(weighted, size=64, replace=False)
        simulation_states = replay.simulation.sample(64, rng)[0]
        su = torch.as_tensor(states[iu], dtype=torch.float32, device=agent.device)
        au = torch.as_tensor(actions[iu], dtype=torch.float32, device=agent.device)
        sw = torch.as_tensor(states[iw], dtype=torch.float32, device=agent.device)
        ss = torch.as_tensor(simulation_states, dtype=torch.float32, device=agent.device)

        current_u = deterministic_action(agent.actor, su)
        current_w = deterministic_action(agent.actor, sw)
        current_s = deterministic_action(agent.actor, ss)
        with torch.no_grad():
            anchor_w = deterministic_action(source_actor, sw)
            anchor_s = deterministic_action(source_actor, ss)
        # The V20 deterministic hardware command is the unweighted behavior
        # target.  Weighted and simulation states explicitly retain the source
        # policy, preventing the targeted correction from becoming global drift.
        bc_loss = F.smooth_l1_loss(current_u, au, beta=0.05)
        weighted_anchor_loss = F.mse_loss(current_w, anchor_w)
        simulation_anchor_loss = F.mse_loss(current_s, anchor_s)
        noisy_u = su.clone()
        noisy_u[:, 0] += torch.randn_like(noisy_u[:, 0]) * 0.003
        alpha = torch.atan2(noisy_u[:, 1], noisy_u[:, 2])
        alpha += torch.randn_like(alpha) * np.deg2rad(0.25)
        noisy_u[:, 1], noisy_u[:, 2] = torch.sin(alpha), torch.cos(alpha)
        noisy_u[:, 3] += torch.randn_like(noisy_u[:, 3]) * 0.005
        noisy_u[:, 4] += torch.randn_like(noisy_u[:, 4]) * 0.005
        noise_loss = F.mse_loss(
            deterministic_action(agent.actor, noisy_u), current_u.detach()
        )
        loss = bc_loss + 5.0 * weighted_anchor_loss + 20.0 * simulation_anchor_loss + 0.5 * noise_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), max_norm=1.0)
        optimizer.step()

        if step in checkpoints:
            label = f"targeted_s{step:04d}"
            result = screen(label, step)
            result["losses"] = {
                "total": float(loss.item()),
                "unweighted_behavior_cloning": float(bc_loss.item()),
                "weighted_anchor": float(weighted_anchor_loss.item()),
                "simulation_anchor": float(simulation_anchor_loss.item()),
                "noise_consistency": float(noise_loss.item()),
            }
            checkpoint = {
                "format": "furuta_v20_v11_targeted_upright_candidate_v1",
                "source_retention_seed": str(Path(args.seed_checkpoint).resolve()),
                "source_actor_sha256": source_actor_hash,
                "distillation_steps": step,
                "actor_source_mse": result["actor_source_mse"],
                "gate_pass": result["gate_pass"],
                "config": config,
                "agent": agent.state_dict(),
                "condition_replay": replay.state_dict(),
                "screen": result,
                "deployment_status": "simulation screen only; not deployable",
            }
            checkpoint_path = output / f"{label}.pt"
            torch.save(checkpoint, checkpoint_path)
            result["checkpoint"] = str(checkpoint_path)
            (output / f"screen_{label}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            history.append(result)

    qualified = [result for result in history if result["gate_pass"]]
    selected = max(
        qualified,
        key=lambda item: (
            item["unweighted_upright"]["balance_time_mean_s"],
            item["unweighted_downward"]["balance_time_mean_s"],
            item["weighted_upright"]["balance_time_mean_s"],
        ),
        default=None,
    )
    report = {
        "status": "PASS" if selected is not None else "NO_CANDIDATE_PROMOTED",
        "method": "V20 upright behavior distillation with weighted and simulation source-policy anchoring",
        "source_actor_sha256": source_actor_hash,
        "unweighted_upright_transition_count": int(len(unweighted_upright)),
        "weighted_transition_count": int(len(weighted)),
        "checkpoints": checkpoints,
        "candidate_count": len(history),
        "qualified_count": len(qualified),
        "selected": selected,
        "elapsed_seconds": time.time() - started,
        "deployment_status": "not deployable until expanded deterministic validation passes",
    }
    (output / "targeted_refinement_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "qualified_count": len(qualified),
        "selected": None if selected is None else selected["checkpoint"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
