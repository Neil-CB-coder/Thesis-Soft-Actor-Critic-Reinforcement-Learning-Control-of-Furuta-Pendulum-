"""Relabel stored V8 hardware replay with an aligned software-theta guard."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from condition_replay import ConditionAwareReplay
from v8_hardware_transitions import V8Semantics


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--model-xml", type=Path, required=True)
    parser.add_argument("--theta-guard-deg", type=float, required=True)
    parser.add_argument("--software-theta-limit-deg", type=float, required=True)
    parser.add_argument("--upright-theta-center-weight", type=float, default=0.0)
    parser.add_argument("--upright-theta-center-sigma-deg", type=float, default=20.0)
    parser.add_argument("--upright-theta-center-limit-deg", type=float, default=100.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.theta_guard_deg < args.software_theta_limit_deg:
        raise ValueError("theta guard must satisfy 0 <= guard < software limit")
    if args.upright_theta_center_weight < 0.0:
        raise ValueError("upright theta center weight must be nonnegative")
    if args.upright_theta_center_sigma_deg <= 0.0:
        raise ValueError("upright theta center sigma must be positive")
    if args.upright_theta_center_limit_deg <= 0.0:
        raise ValueError("upright theta center limit must be positive")
    if args.checkpoint.resolve() == args.output.resolve():
        raise ValueError("Output must not overwrite the source checkpoint")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "furuta_v8_online_checkpoint_v1":
        raise ValueError("Unsupported online checkpoint format")
    if checkpoint.get("hardware_reward_override") is not None:
        raise ValueError("Checkpoint hardware rewards were already overridden")

    semantics = V8Semantics.from_files(args.training_config, args.model_xml)
    replay = ConditionAwareReplay.from_state_dict(checkpoint["condition_replay"])
    condition_reports = {}
    for condition, bucket in sorted(replay.conditions.items()):
        old_rewards = np.asarray(bucket.data["rewards"], dtype=np.float64)
        new_rewards = np.empty_like(old_rewards)
        guard_components = np.empty_like(old_rewards)
        upright_center_components = np.empty_like(old_rewards)
        for index, (next_state, action, done) in enumerate(
            zip(
                bucket.data["next_states"],
                bucket.data["actions"],
                bucket.data["dones"],
            )
        ):
            reward, components = semantics.reward_from_observation(
                next_state,
                float(np.asarray(action).reshape(-1)[0]),
                safety_terminal=bool(done),
                theta_guard_deg=args.theta_guard_deg,
                theta_guard_limit_deg=args.software_theta_limit_deg,
                upright_theta_center_weight=args.upright_theta_center_weight,
                upright_theta_center_sigma_deg=args.upright_theta_center_sigma_deg,
                upright_theta_center_limit_deg=args.upright_theta_center_limit_deg,
            )
            new_rewards[index] = reward
            guard_components[index] = components["theta_guard"]
            upright_center_components[index] = components["upright_theta_center"]
        if not np.isfinite(new_rewards).all():
            raise FloatingPointError(f"Non-finite relabeled rewards for {condition}")
        bucket.data["rewards"] = [float(value) for value in new_rewards]
        change = new_rewards - old_rewards
        condition_reports[condition] = {
            "transition_count": int(len(new_rewards)),
            "terminal_count": int(sum(bool(value) for value in bucket.data["dones"])),
            "guard_affected_count": int(np.count_nonzero(guard_components < 0.0)),
            "upright_center_affected_count": int(
                np.count_nonzero(upright_center_components < -1e-9)
            ),
            "upright_center_component_mean": float(
                upright_center_components.mean()
            ),
            "upright_center_component_min": float(
                upright_center_components.min()
            ),
            "old_reward_mean": float(old_rewards.mean()),
            "new_reward_mean": float(new_rewards.mean()),
            "reward_change_mean": float(change.mean()),
            "reward_change_min": float(change.min()),
            "reward_change_max": float(change.max()),
        }

    override = {
        "format": "furuta_v8_hardware_reward_override_v1",
        "theta_observation_normalization_deg": float(
            checkpoint["config"]["environment"]["theta_limit_deg"]
        ),
        "theta_guard_deg": float(args.theta_guard_deg),
        "theta_guard_limit_deg": float(args.software_theta_limit_deg),
        "theta_guard_penalty_weight": float(semantics.theta_guard_penalty_weight),
        "terminal_penalty": float(semantics.theta_limit_penalty),
        "upright_theta_center_weight": float(
            args.upright_theta_center_weight
        ),
        "upright_theta_center_sigma_deg": float(
            args.upright_theta_center_sigma_deg
        ),
        "upright_theta_center_limit_deg": float(
            args.upright_theta_center_limit_deg
        ),
        "scope": "hardware replay conditions only; simulation replay unchanged",
    }
    report = {
        "status": "PASS",
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "hardware_reward_override": override,
        "conditions": condition_reports,
    }
    checkpoint["condition_replay"] = replay.state_dict()
    checkpoint["hardware_reward_override"] = override
    checkpoint["last_reward_relabel_report"] = report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(args.output)
    report["output"] = str(args.output.resolve())
    report["output_sha256"] = sha256(args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
