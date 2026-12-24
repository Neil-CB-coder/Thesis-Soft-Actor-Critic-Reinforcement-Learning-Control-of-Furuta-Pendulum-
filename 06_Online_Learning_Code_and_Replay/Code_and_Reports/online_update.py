"""Run bounded SAC updates from a condition-aware V8 online checkpoint."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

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
    parser.add_argument("--seed-code-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument(
        "--update-mode",
        choices=("full", "critic-only", "conservative-bc"),
        default="full",
        help=(
            "Use critic-only to freeze the actor, or conservative-bc for a "
            "normalized SAC actor update with behavior preservation and a "
            "source-actor anchor"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate-scale", type=float, default=0.1)
    parser.add_argument(
        "--simulation-batch-fraction",
        type=float,
        help=(
            "Override the retained-simulation fraction for this checkpoint and "
            "all descendants. Omit to preserve the source checkpoint value."
        ),
    )
    parser.add_argument(
        "--priority-condition",
        help="Condition whose allocation receives a near-upright sampling quota",
    )
    parser.add_argument(
        "--priority-fraction",
        type=float,
        default=0.0,
        help="Fraction of the selected condition allocation reserved for priority samples",
    )
    parser.add_argument(
        "--priority-upright-deg",
        type=float,
        default=20.0,
        help="Priority pool includes transitions ending within this upright error",
    )
    parser.add_argument(
        "--hardware-dataset",
        type=Path,
        action="append",
        default=[],
        help=(
            "Converted hardware replay dataset to append before updating. "
            "May be specified more than once."
        ),
    )
    parser.add_argument(
        "--condition-weight",
        action="append",
        default=[],
        metavar="NAME=WEIGHT",
        help=(
            "Explicit share of the non-simulation batch for one condition. "
            "Specify every active condition when used."
        ),
    )
    parser.add_argument(
        "--behavior-dataset",
        type=Path,
        action="append",
        default=[],
        help=(
            "Hardware replay dataset providing stable behavior targets for "
            "conservative-bc; may be specified more than once"
        ),
    )
    parser.add_argument("--behavior-batch-size", type=int, default=128)
    parser.add_argument("--behavior-weight", type=float, default=0.25)
    parser.add_argument("--actor-anchor-weight", type=float, default=2.0)
    parser.add_argument(
        "--actor-anchor-checkpoint",
        type=Path,
        help=(
            "Fixed accepted checkpoint whose deterministic actor is the anchor; "
            "defaults to the source checkpoint"
        ),
    )
    parser.add_argument("--behavior-upright-deg", type=float, default=20.0)
    parser.add_argument("--behavior-max-theta-deg", type=float, default=80.0)
    parser.add_argument(
        "--behavior-max-theta-speed-deg-s", type=float, default=200.0
    )
    parser.add_argument(
        "--behavior-max-alpha-speed-deg-s", type=float, default=200.0
    )
    parser.add_argument(
        "--behavior-advantage-temperature", type=float, default=10.0
    )
    parser.add_argument("--behavior-min-advantage-weight", type=float, default=0.2)
    parser.add_argument("--behavior-max-advantage-weight", type=float, default=5.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def append_hardware_dataset(
    replay: ConditionAwareReplay,
    dataset_path: Path,
) -> dict:
    dataset_path = dataset_path.resolve()
    dataset_sha256 = sha256(dataset_path)
    with np.load(dataset_path, allow_pickle=False) as archive:
        missing = [name for name in (*FIELDS, "conditions") if name not in archive.files]
        if missing:
            raise ValueError(
                f"Hardware dataset {dataset_path} is missing arrays: {missing}"
            )
        arrays = {name: archive[name] for name in (*FIELDS, "conditions")}

    count = len(arrays["rewards"])
    if any(len(arrays[name]) != count for name in (*FIELDS, "conditions")):
        raise ValueError(f"Hardware dataset {dataset_path} has inconsistent lengths")
    for name in ("states", "actions", "rewards", "next_states"):
        if not np.isfinite(arrays[name]).all():
            raise ValueError(f"Hardware dataset {dataset_path} has non-finite {name}")

    condition_counts = {}
    for raw_label in np.unique(arrays["conditions"]):
        label = str(raw_label)
        mask = arrays["conditions"] == raw_label
        label_count = int(mask.sum())
        replay.add_condition_arrays(
            label,
            {name: arrays[name][mask] for name in FIELDS},
        )
        condition_counts[label] = label_count
    return {
        "path": str(dataset_path),
        "sha256": dataset_sha256,
        "transition_count": count,
        "condition_counts": condition_counts,
    }


def build_agent(config: dict, seed_code_dir: Path):
    sys.path.insert(0, str(seed_code_dir.resolve()))
    from sac_agent import SACAgent

    settings = config["agent"]
    return SACAgent(
        state_dim=5,
        action_dim=1,
        action_low=-1.0,
        action_high=1.0,
        hidden_dim=int(settings["hidden_dim"]),
        learning_rate=float(settings["learning_rate"]),
        gamma=float(settings["gamma"]),
        tau=float(settings["tau"]),
        alpha_learning_rate=float(settings["alpha_learning_rate"]),
    )


def deterministic_actions(agent, states: np.ndarray) -> np.ndarray:
    tensor = torch.as_tensor(states, dtype=torch.float32, device=agent.device)
    with torch.no_grad():
        mean, _ = agent.actor(tensor)
        values = torch.tanh(mean) * agent.actor.action_scale + agent.actor.action_bias
    return values.cpu().numpy()


def deterministic_actor_actions(actor, states: torch.Tensor) -> torch.Tensor:
    mean, _ = actor(states)
    return torch.tanh(mean) * actor.action_scale + actor.action_bias


def load_behavior_pool(
    dataset_paths: list[Path],
    config: dict,
    upright_deg: float,
    max_theta_deg: float,
    max_theta_speed_deg_s: float,
    max_alpha_speed_deg_s: float,
) -> tuple[dict[str, np.ndarray], dict]:
    """Load low-velocity, upright-preserving hardware transitions.

    Requiring both the current and next observations to satisfy the envelope
    excludes high-speed upright crossings that look successful by angle alone.
    """
    environment = config["environment"]
    theta_scale = float(environment["theta_limit_deg"])
    theta_speed_scale = float(environment["theta_velocity_scale_deg_s"])
    alpha_speed_scale = float(environment["alpha_velocity_scale_deg_s"])
    selected_states = []
    selected_actions = []
    sources = []
    for raw_path in dataset_paths:
        path = raw_path.resolve()
        with np.load(path, allow_pickle=False) as archive:
            required = ("states", "actions", "next_states", "dones")
            missing = [name for name in required if name not in archive.files]
            if missing:
                raise ValueError(f"Behavior dataset {path} is missing arrays: {missing}")
            states = np.asarray(archive["states"], dtype=np.float32)
            actions = np.asarray(archive["actions"], dtype=np.float32)
            next_states = np.asarray(archive["next_states"], dtype=np.float32)
            dones = np.asarray(archive["dones"], dtype=np.bool_)
        count = len(states)
        if count == 0 or any(len(values) != count for values in (actions, next_states, dones)):
            raise ValueError(f"Behavior dataset {path} has inconsistent lengths")
        if states.ndim != 2 or states.shape[1] != 5 or next_states.shape != states.shape:
            raise ValueError(f"Behavior dataset {path} must contain five-state observations")
        if actions.ndim != 2 or actions.shape[1] != 1:
            raise ValueError(f"Behavior dataset {path} must contain one-dimensional actions")
        if not all(np.isfinite(values).all() for values in (states, actions, next_states)):
            raise ValueError(f"Behavior dataset {path} contains non-finite values")

        current_alpha = np.abs(np.arctan2(states[:, 1], states[:, 2]))
        next_alpha = np.abs(np.arctan2(next_states[:, 1], next_states[:, 2]))
        mask = (
            (current_alpha <= np.deg2rad(upright_deg))
            & (next_alpha <= np.deg2rad(upright_deg))
            & (np.abs(states[:, 0]) * theta_scale <= max_theta_deg)
            & (np.abs(next_states[:, 0]) * theta_scale <= max_theta_deg)
            & (np.abs(states[:, 3]) * theta_speed_scale <= max_theta_speed_deg_s)
            & (np.abs(next_states[:, 3]) * theta_speed_scale <= max_theta_speed_deg_s)
            & (np.abs(states[:, 4]) * alpha_speed_scale <= max_alpha_speed_deg_s)
            & (np.abs(next_states[:, 4]) * alpha_speed_scale <= max_alpha_speed_deg_s)
            & ~dones
        )
        selected_states.append(states[mask])
        selected_actions.append(actions[mask])
        sources.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "transition_count": count,
                "selected_transition_count": int(mask.sum()),
            }
        )
    states = np.concatenate(selected_states) if selected_states else np.empty((0, 5), np.float32)
    actions = np.concatenate(selected_actions) if selected_actions else np.empty((0, 1), np.float32)
    if not len(states):
        raise ValueError(
            "No behavior transitions passed the upright and low-velocity filters"
        )
    report = {
        "selection": {
            "requires_current_and_next_upright": True,
            "upright_deg": float(upright_deg),
            "max_theta_deg": float(max_theta_deg),
            "max_theta_speed_deg_s": float(max_theta_speed_deg_s),
            "max_alpha_speed_deg_s": float(max_alpha_speed_deg_s),
            "terminal_transitions_excluded": True,
        },
        "sources": sources,
        "selected_transition_count": int(len(states)),
    }
    return {"states": states, "actions": actions}, report


def critic_only_update(agent, replay: ConditionAwareReplay, batch_size: int) -> dict:
    """Fit twin critics and their targets while leaving actor and alpha frozen."""
    states, actions, rewards, next_states, dones = replay.sample(batch_size)
    states = torch.as_tensor(states, dtype=torch.float32, device=agent.device)
    actions = torch.as_tensor(actions, dtype=torch.float32, device=agent.device)
    rewards = torch.as_tensor(
        rewards, dtype=torch.float32, device=agent.device
    ).unsqueeze(1)
    next_states = torch.as_tensor(
        next_states, dtype=torch.float32, device=agent.device
    )
    dones = torch.as_tensor(
        dones, dtype=torch.float32, device=agent.device
    ).unsqueeze(1)
    with torch.no_grad():
        next_actions, next_log_probs, _ = agent.actor.sample(next_states)
        target_q = torch.minimum(
            agent.target_critic_1(next_states, next_actions),
            agent.target_critic_2(next_states, next_actions),
        )
        target_q = rewards + agent.gamma * (1.0 - dones) * (
            target_q - agent.alpha.detach() * next_log_probs
        )
    critic_1_loss = F.mse_loss(agent.critic_1(states, actions), target_q)
    critic_2_loss = F.mse_loss(agent.critic_2(states, actions), target_q)
    agent.critic_1_optimizer.zero_grad(set_to_none=True)
    critic_1_loss.backward()
    agent.critic_1_optimizer.step()
    agent.critic_2_optimizer.zero_grad(set_to_none=True)
    critic_2_loss.backward()
    agent.critic_2_optimizer.step()
    with torch.no_grad():
        for target, source in (
            (agent.target_critic_1, agent.critic_1),
            (agent.target_critic_2, agent.critic_2),
        ):
            for target_param, source_param in zip(
                target.parameters(), source.parameters()
            ):
                target_param.mul_(1.0 - agent.tau)
                target_param.add_(agent.tau * source_param)
    return {
        "critic_1_loss": float(critic_1_loss.item()),
        "critic_2_loss": float(critic_2_loss.item()),
        "alpha": float(agent.alpha.detach().item()),
    }


def conservative_bc_update(
    agent,
    replay: ConditionAwareReplay,
    batch_size: int,
    behavior_pool: dict[str, np.ndarray],
    behavior_batch_size: int,
    behavior_weight: float,
    actor_anchor_weight: float,
    advantage_temperature: float,
    min_advantage_weight: float,
    max_advantage_weight: float,
    reference_actor,
    behavior_rng: np.random.Generator,
) -> dict:
    """Run SAC with bounded behavior preservation and source-actor anchoring."""
    states, actions, rewards, next_states, dones = replay.sample(batch_size)
    states = torch.as_tensor(states, dtype=torch.float32, device=agent.device)
    actions = torch.as_tensor(actions, dtype=torch.float32, device=agent.device)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=agent.device).unsqueeze(1)
    next_states = torch.as_tensor(next_states, dtype=torch.float32, device=agent.device)
    dones = torch.as_tensor(dones, dtype=torch.float32, device=agent.device).unsqueeze(1)

    with torch.no_grad():
        next_actions, next_log_probs, _ = agent.actor.sample(next_states)
        target_q = torch.minimum(
            agent.target_critic_1(next_states, next_actions),
            agent.target_critic_2(next_states, next_actions),
        )
        target_q = rewards + agent.gamma * (1.0 - dones) * (
            target_q - agent.alpha.detach() * next_log_probs
        )
    critic_1_loss = F.mse_loss(agent.critic_1(states, actions), target_q)
    critic_2_loss = F.mse_loss(agent.critic_2(states, actions), target_q)
    agent.critic_1_optimizer.zero_grad(set_to_none=True)
    critic_1_loss.backward()
    agent.critic_1_optimizer.step()
    agent.critic_2_optimizer.zero_grad(set_to_none=True)
    critic_2_loss.backward()
    agent.critic_2_optimizer.step()

    behavior_indices = behavior_rng.choice(
        len(behavior_pool["states"]),
        size=behavior_batch_size,
        replace=behavior_batch_size > len(behavior_pool["states"]),
    )
    behavior_states = torch.as_tensor(
        behavior_pool["states"][behavior_indices],
        dtype=torch.float32,
        device=agent.device,
    )
    behavior_actions = torch.as_tensor(
        behavior_pool["actions"][behavior_indices],
        dtype=torch.float32,
        device=agent.device,
    )

    agent.critic_1.requires_grad_(False)
    agent.critic_2.requires_grad_(False)
    new_actions, log_probs, _ = agent.actor.sample(states)
    actor_q = torch.minimum(
        agent.critic_1(states, new_actions),
        agent.critic_2(states, new_actions),
    )
    raw_sac_actor_loss = (agent.alpha.detach() * log_probs - actor_q).mean()
    q_scale = actor_q.abs().mean().detach().clamp(min=1.0)
    normalized_sac_actor_loss = raw_sac_actor_loss / q_scale

    behavior_predictions = deterministic_actor_actions(agent.actor, behavior_states)
    with torch.no_grad():
        behavior_q = torch.minimum(
            agent.critic_1(behavior_states, behavior_actions),
            agent.critic_2(behavior_states, behavior_actions),
        )
        policy_q = torch.minimum(
            agent.critic_1(behavior_states, behavior_predictions.detach()),
            agent.critic_2(behavior_states, behavior_predictions.detach()),
        )
        advantages = behavior_q - policy_q
        log_weights = torch.clamp(
            advantages / advantage_temperature,
            min=math.log(min_advantage_weight),
            max=math.log(max_advantage_weight),
        )
        advantage_weights = torch.exp(log_weights)
        advantage_weights = advantage_weights / advantage_weights.mean().clamp(min=1e-6)
    behavior_loss = (
        advantage_weights * (behavior_predictions - behavior_actions).pow(2)
    ).mean()

    current_deterministic_actions = deterministic_actor_actions(agent.actor, states)
    with torch.no_grad():
        reference_actions = deterministic_actor_actions(reference_actor, states)
    actor_anchor_loss = F.mse_loss(current_deterministic_actions, reference_actions)
    total_actor_loss = (
        normalized_sac_actor_loss
        + behavior_weight * behavior_loss
        + actor_anchor_weight * actor_anchor_loss
    )
    agent.actor_optimizer.zero_grad(set_to_none=True)
    total_actor_loss.backward()
    agent.actor_optimizer.step()
    agent.critic_1.requires_grad_(True)
    agent.critic_2.requires_grad_(True)

    alpha_loss = -(
        agent.log_alpha * (log_probs.detach() + agent.target_entropy)
    ).mean()
    agent.alpha_optimizer.zero_grad(set_to_none=True)
    alpha_loss.backward()
    agent.alpha_optimizer.step()

    with torch.no_grad():
        for target, source in (
            (agent.target_critic_1, agent.critic_1),
            (agent.target_critic_2, agent.critic_2),
        ):
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.mul_(1.0 - agent.tau)
                target_param.add_(agent.tau * source_param)
    return {
        "critic_1_loss": float(critic_1_loss.item()),
        "critic_2_loss": float(critic_2_loss.item()),
        "raw_sac_actor_loss": float(raw_sac_actor_loss.item()),
        "normalized_sac_actor_loss": float(normalized_sac_actor_loss.item()),
        "behavior_loss": float(behavior_loss.item()),
        "actor_anchor_loss": float(actor_anchor_loss.item()),
        "total_actor_loss": float(total_actor_loss.item()),
        "behavior_advantage_mean": float(advantages.mean().item()),
        "behavior_positive_advantage_fraction": float((advantages > 0.0).float().mean().item()),
        "behavior_advantage_weight_max": float(advantage_weights.max().item()),
        "alpha_loss": float(alpha_loss.item()),
        "alpha": float(agent.alpha.detach().item()),
    }


def main():
    args = parse_args()
    if args.updates < 0 or args.batch_size <= 0 or args.behavior_batch_size <= 0:
        raise ValueError("updates must be nonnegative and batch-size positive")
    if not 0.0 < args.learning_rate_scale <= 1.0:
        raise ValueError("learning-rate-scale must be in (0, 1]")
    if (
        args.simulation_batch_fraction is not None
        and not 0.0 < args.simulation_batch_fraction < 1.0
    ):
        raise ValueError("simulation-batch-fraction must be in (0, 1)")
    if args.priority_condition is None and args.priority_fraction != 0.0:
        raise ValueError("--priority-fraction requires --priority-condition")
    if args.priority_condition is not None and not 0.0 < args.priority_fraction <= 1.0:
        raise ValueError(
            "--priority-condition requires --priority-fraction in (0, 1]"
        )
    if args.update_mode == "conservative-bc" and not args.behavior_dataset:
        raise ValueError("conservative-bc requires at least one --behavior-dataset")
    if args.update_mode != "conservative-bc" and args.behavior_dataset:
        raise ValueError("--behavior-dataset is only valid for conservative-bc")
    if args.update_mode != "conservative-bc" and args.actor_anchor_checkpoint:
        raise ValueError("--actor-anchor-checkpoint is only valid for conservative-bc")
    if args.behavior_weight <= 0.0 or args.actor_anchor_weight <= 0.0:
        raise ValueError("behavior and actor-anchor weights must be positive")
    if args.behavior_advantage_temperature <= 0.0:
        raise ValueError("behavior advantage temperature must be positive")
    if not 0.0 < args.behavior_min_advantage_weight <= 1.0:
        raise ValueError("minimum advantage weight must be in (0, 1]")
    if args.behavior_max_advantage_weight < 1.0:
        raise ValueError("maximum advantage weight must be at least 1")
    for name, value in (
        ("behavior-upright-deg", args.behavior_upright_deg),
        ("behavior-max-theta-deg", args.behavior_max_theta_deg),
        ("behavior-max-theta-speed-deg-s", args.behavior_max_theta_speed_deg_s),
        ("behavior-max-alpha-speed-deg-s", args.behavior_max_alpha_speed_deg_s),
    ):
        if value <= 0.0:
            raise ValueError(f"{name} must be positive")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "furuta_v8_online_checkpoint_v1":
        raise ValueError("Unsupported online checkpoint format")
    replay = ConditionAwareReplay.from_state_dict(checkpoint["condition_replay"])
    source_simulation_batch_fraction = replay.simulation_batch_fraction
    if args.simulation_batch_fraction is not None:
        replay.set_simulation_batch_fraction(args.simulation_batch_fraction)
    imported_datasets = list(checkpoint.get("imported_hardware_datasets", []))
    imported_hashes = {item["sha256"] for item in imported_datasets}
    newly_imported = []
    for dataset_path in args.hardware_dataset:
        dataset_hash = sha256(dataset_path)
        if dataset_hash in imported_hashes:
            raise ValueError(
                f"Hardware dataset was already imported: {dataset_path} ({dataset_hash})"
            )
        record = append_hardware_dataset(replay, dataset_path)
        imported_datasets.append(record)
        newly_imported.append(record)
        imported_hashes.add(dataset_hash)
    condition_weights = None
    if args.condition_weight:
        parsed_weights = {}
        for item in args.condition_weight:
            name, separator, raw_value = item.partition("=")
            if not separator or not name:
                raise ValueError(
                    f"Invalid --condition-weight {item!r}; expected NAME=WEIGHT"
                )
            if name in parsed_weights:
                raise ValueError(f"Duplicate condition weight: {name}")
            parsed_weights[name] = float(raw_value)
        condition_weights = replay.configure_condition_sampling_weights(
            parsed_weights
        )
    priority_sampling = None
    if args.priority_condition is not None:
        priority_sampling = replay.configure_near_upright_priority(
            args.priority_condition,
            args.priority_fraction,
            args.priority_upright_deg,
        )
    agent = build_agent(checkpoint["config"], args.seed_code_dir)
    agent.load_state_dict(checkpoint["agent"])
    reference_actor = None
    behavior_pool = None
    behavior_report = None
    anchor_report = None
    behavior_rng = np.random.default_rng(20261031)
    if args.update_mode == "conservative-bc":
        anchor_path = (args.actor_anchor_checkpoint or args.checkpoint).resolve()
        anchor_checkpoint = torch.load(
            anchor_path, map_location="cpu", weights_only=False
        )
        if anchor_checkpoint.get("format") != "furuta_v8_online_checkpoint_v1":
            raise ValueError("Unsupported actor anchor checkpoint format")
        anchor_agent = build_agent(anchor_checkpoint["config"], args.seed_code_dir)
        anchor_agent.load_state_dict(anchor_checkpoint["agent"])
        reference_actor = copy.deepcopy(anchor_agent.actor).to(agent.device)
        reference_actor.eval()
        reference_actor.requires_grad_(False)
        anchor_report = {
            "path": str(anchor_path),
            "sha256": sha256(anchor_path),
            "online_update_count": int(anchor_checkpoint.get("online_update_count", 0)),
        }
        behavior_pool, behavior_report = load_behavior_pool(
            args.behavior_dataset,
            checkpoint["config"],
            args.behavior_upright_deg,
            args.behavior_max_theta_deg,
            args.behavior_max_theta_speed_deg_s,
            args.behavior_max_alpha_speed_deg_s,
        )
    settings = checkpoint["config"]["agent"]
    optimizer_rates = (
        (agent.actor_optimizer, float(settings["learning_rate"])),
        (agent.critic_1_optimizer, float(settings["learning_rate"])),
        (agent.critic_2_optimizer, float(settings["learning_rate"])),
        (agent.alpha_optimizer, float(settings["alpha_learning_rate"])),
    )
    effective_learning_rates = []
    for optimizer, base_rate in optimizer_rates:
        effective_rate = base_rate * args.learning_rate_scale
        for group in optimizer.param_groups:
            group["lr"] = effective_rate
        effective_learning_rates.append(effective_rate)

    validation_states = np.asarray(
        replay.simulation.data["states"][:128]
        + sum(
            (bucket.data["states"][:128] for bucket in replay.conditions.values()),
            [],
        ),
        dtype=np.float32,
    )
    before = deterministic_actions(agent, validation_states)
    losses = []
    for _ in range(args.updates):
        if args.update_mode == "critic-only":
            result = critic_only_update(agent, replay, args.batch_size)
        elif args.update_mode == "conservative-bc":
            result = conservative_bc_update(
                agent,
                replay,
                args.batch_size,
                behavior_pool,
                args.behavior_batch_size,
                args.behavior_weight,
                args.actor_anchor_weight,
                args.behavior_advantage_temperature,
                args.behavior_min_advantage_weight,
                args.behavior_max_advantage_weight,
                reference_actor,
                behavior_rng,
            )
        else:
            result = agent.update(replay, args.batch_size)
        if not all(math.isfinite(value) for value in result.values()):
            raise FloatingPointError(f"Non-finite SAC update: {result}")
        losses.append(result)
    after = deterministic_actions(agent, validation_states)
    differences = np.abs(after - before)
    report = {
        "status": "PASS",
        "source_checkpoint": str(args.checkpoint),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "updates_executed": args.updates,
        "update_mode": args.update_mode,
        "saved": args.output is not None,
        "batch_size": args.batch_size,
        "learning_rate_scale": args.learning_rate_scale,
        "source_simulation_batch_fraction": source_simulation_batch_fraction,
        "simulation_batch_fraction": replay.simulation_batch_fraction,
        "condition_sampling_weights": (
            condition_weights or replay.condition_sampling_weights
        ),
        "effective_learning_rates": {
            "actor": effective_learning_rates[0],
            "critic_1": effective_learning_rates[1],
            "critic_2": effective_learning_rates[2],
            "alpha": effective_learning_rates[3],
        },
        "simulation_replay_count": len(replay.simulation),
        "condition_counts": replay.condition_counts(),
        "priority_sampling": priority_sampling,
        "actor_regularization": (
            {
                "method": "normalized_sac_plus_advantage_weighted_behavior_and_source_anchor",
                "behavior_weight": args.behavior_weight,
                "actor_anchor_weight": args.actor_anchor_weight,
                "actor_anchor_checkpoint": anchor_report,
                "behavior_batch_size": args.behavior_batch_size,
                "advantage_temperature": args.behavior_advantage_temperature,
                "min_advantage_weight": args.behavior_min_advantage_weight,
                "max_advantage_weight": args.behavior_max_advantage_weight,
                "behavior_pool": behavior_report,
            }
            if behavior_report is not None
            else None
        ),
        "newly_imported_hardware_datasets": newly_imported,
        "hardware_transition_count": int(
            checkpoint.get("hardware_transition_count", 0)
            + sum(item["transition_count"] for item in newly_imported)
        ),
        "source_online_update_count": int(
            checkpoint.get("online_update_count", 0)
        ),
        "source_critic_recalibration_update_count": int(
            checkpoint.get("critic_recalibration_update_count", 0)
        ),
        "validation_state_count": len(validation_states),
        "deterministic_action_change_mean": float(differences.mean()),
        "deterministic_action_change_max": float(differences.max()),
        "latest_losses": losses[-1] if losses else None,
    }
    if args.output is not None:
        checkpoint["agent"] = agent.state_dict()
        checkpoint["condition_replay"] = replay.state_dict()
        checkpoint["imported_hardware_datasets"] = imported_datasets
        checkpoint["hardware_transition_count"] = report["hardware_transition_count"]
        if args.update_mode == "critic-only":
            checkpoint["critic_recalibration_update_count"] = int(
                checkpoint.get("critic_recalibration_update_count", 0)
            ) + args.updates
        else:
            checkpoint["online_update_count"] = int(
                checkpoint.get("online_update_count", 0)
            ) + args.updates
        checkpoint["last_update_report"] = report
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(args.output)
        report["output"] = str(args.output)
        report["output_sha256"] = sha256(args.output)
        args.output.with_suffix(".json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

