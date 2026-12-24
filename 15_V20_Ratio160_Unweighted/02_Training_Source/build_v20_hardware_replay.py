"""Build a six-state V20 replay dataset from commissioning CSV logs.

The dataset is intentionally not behavior cloning.  Logged actions are retained
only as SAC transitions.  A clean, centered episode may be repeated to balance
the four failure trajectories, while failure episodes contribute only their
capture-and-recovery portions so the original swing-up policy remains anchored.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
ONLINE_TOOLS = ROOT.parent / "v8_online_learning"
if str(ONLINE_TOOLS) not in sys.path:
    sys.path.insert(0, str(ONLINE_TOOLS))

from v8_hardware_transitions import (  # noqa: E402
    V8Semantics,
    _transition_action,
    companion_metadata,
    read_rows,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def smooth_gate(value: float, inner: float, outer: float) -> float:
    if outer <= inner:
        return 1.0
    x = float(np.clip((value - inner) / (outer - inner), 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def six_state_observation(semantics: V8Semantics, row: dict[str, str]) -> np.ndarray:
    base = semantics.observation(row)
    pending = float(row.get("pending_command_observation") or 0.0)
    return np.concatenate((base, np.asarray([pending], dtype=np.float32)))


def normalized_energy_error(
    semantics: V8Semantics, alpha: float, alpha_dot: float
) -> float:
    normalized = (
        math.cos(alpha)
        + 0.5
        * semantics.pendulum_hinge_inertia
        * alpha_dot**2
        / semantics.pendulum_gravity_energy
    )
    return abs(normalized - 1.0)


def reward_transition(
    semantics: V8Semantics,
    config: dict,
    current: dict[str, str],
    following: dict[str, str],
    action: float,
    previous_action: float,
    capture_active: bool,
) -> tuple[float, bool, dict[str, float]]:
    env = config["environment"]
    weights = {name: float(value) for name, value in env["reward_weights"].items()}
    theta, alpha, theta_dot, alpha_dot = semantics.physical_state(following)
    previous_theta, previous_alpha, _, previous_alpha_dot = semantics.physical_state(
        current
    )
    abs_alpha = abs(alpha)
    upright_angle = math.radians(10.0)
    capture_loss_angle = math.radians(float(env["capture_loss_angle_deg"]))
    capture_angle = math.radians(float(env["capture_angle_deg"]))

    is_upright = abs_alpha <= upright_angle
    capture_event = False
    capture_loss_event = False
    if not capture_active and is_upright:
        capture_active = True
        capture_event = True
    elif capture_active and abs_alpha >= capture_loss_angle:
        capture_active = False
        capture_loss_event = True

    is_stable = (
        is_upright
        and abs(alpha_dot) <= math.radians(20.0)
        and abs(theta) <= math.radians(float(env["stable_theta_limit_deg"]))
        and abs(theta_dot) <= math.radians(float(env["stable_theta_dot_deg_s"]))
    )
    angle_score = 1.0 - abs_alpha / math.pi
    energy_error = normalized_energy_error(semantics, alpha, alpha_dot)
    previous_energy_error = normalized_energy_error(
        semantics, previous_alpha, previous_alpha_dot
    )
    energy_gate = smooth_gate(
        abs_alpha,
        math.radians(weights["energy_gate_inner_deg"]),
        math.radians(weights["energy_gate_outer_deg"]),
    )
    incipient_gate = smooth_gate(
        abs_alpha,
        math.radians(weights["incipient_inner_deg"]),
        math.radians(weights["incipient_outer_deg"]),
    )
    fall_scale = max(
        math.radians(weights["incipient_outer_deg"])
        * semantics.alpha_velocity_scale_rad_s,
        np.finfo(float).eps,
    )
    signed_tip_motion = alpha * alpha_dot
    outward_fall = max(signed_tip_motion, 0.0) / fall_scale
    inward_recovery = max(-signed_tip_motion, 0.0) / fall_scale
    capture_proximity = max(0.0, 1.0 - abs_alpha / capture_angle) ** 2
    action_delta = action - previous_action
    center_progress = (abs(previous_theta) - abs(theta)) / math.radians(
        float(env["observation_theta_scale_deg"])
    )
    outward_motion = max(theta * theta_dot, 0.0) / (
        math.radians(float(env["observation_theta_scale_deg"]))
        * semantics.theta_velocity_scale_rad_s
    )
    guard_penalty = semantics.theta_guard_penalty(
        theta,
        guard_rad=math.radians(float(env["theta_guard_deg"])),
        limit_rad=math.radians(float(env["theta_limit_deg"])),
    )
    components = {
        "angle": weights["angle"] * angle_score,
        "energy": weights["energy"] * energy_gate * math.exp(-energy_error),
        "energy_progress": weights["energy_progress"]
        * energy_gate
        * (previous_energy_error - energy_error),
        "upright_bonus": weights["upright_bonus"] if is_upright else 0.0,
        "stable_bonus": weights["stable_bonus"] if is_stable else 0.0,
        "theta": -weights["theta"] * theta**2,
        "theta_dot": -weights["theta_dot"] * theta_dot**2,
        "alpha_dot": -weights["alpha_dot"] * alpha_dot**2,
        "action": -weights["action"] * action**2,
        "capture_alpha_dot": -weights["capture_alpha_dot"]
        * capture_proximity
        * alpha_dot**2,
        "capture_theta": -weights["capture_theta"]
        * capture_proximity
        * theta**2,
        "capture_theta_dot": -weights["capture_theta_dot"]
        * capture_proximity
        * theta_dot**2,
        "capture_action": -weights["capture_action"]
        * capture_proximity
        * action**2,
        "action_delta": -weights["action_delta"] * action_delta**2,
        "capture_action_delta": -weights["capture_action_delta"]
        * capture_proximity
        * action_delta**2,
        "capture_center_progress": weights["capture_center_progress"]
        * capture_proximity
        * center_progress,
        "capture_outward_motion": -weights["capture_outward_motion"]
        * capture_proximity
        * outward_motion,
        "capture_retention": weights["capture_retention"] if capture_active else 0.0,
        "capture_event_bonus": weights["capture_event_bonus"] if capture_event else 0.0,
        "capture_loss": -weights["capture_loss"] if capture_loss_event else 0.0,
        "incipient_fall": -weights["incipient_fall"]
        * incipient_gate
        * outward_fall,
        "incipient_recovery": weights["incipient_recovery"]
        * incipient_gate
        * inward_recovery,
        "theta_guard": -guard_penalty,
    }
    return float(sum(components.values())), capture_active, components


def convert_episode(
    path: Path,
    semantics: V8Semantics,
    config: dict,
    include_from_first_capture: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    rows = read_rows(path)
    count = len(rows) - 1
    states = []
    actions = []
    rewards = []
    next_states = []
    sample_indices = []
    component_sums: dict[str, float] = {}
    capture_active = False
    previous_action = 0.0
    first_capture_index = None

    for index in range(count):
        action, _ = _transition_action(rows[index], rows[index + 1])
        reward, capture_active, components = reward_transition(
            semantics,
            config,
            rows[index],
            rows[index + 1],
            action,
            previous_action,
            capture_active,
        )
        next_alpha = semantics.physical_state(rows[index + 1])[1]
        if first_capture_index is None and abs(next_alpha) <= math.radians(10.0):
            first_capture_index = index
        include = not include_from_first_capture or (
            first_capture_index is not None and index >= max(first_capture_index - 20, 0)
        )
        if include:
            states.append(six_state_observation(semantics, rows[index]))
            actions.append([action])
            rewards.append(reward)
            next_states.append(six_state_observation(semantics, rows[index + 1]))
            sample_indices.append(index)
            for name, value in components.items():
                component_sums[name] = component_sums.get(name, 0.0) + value
        previous_action = action

    arrays = {
        "states": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "next_states": np.asarray(next_states, dtype=np.float32),
        "dones": np.zeros(len(states), dtype=np.bool_),
        "episodes": np.full(len(states), path.stem),
        "sample_indices": np.asarray(sample_indices, dtype=np.int32),
    }
    metadata = companion_metadata(path)
    summary = {
        "file": str(path.resolve()),
        "stem": path.stem,
        "samples": len(rows),
        "transitions_included": len(states),
        "include_policy": (
            "first_capture_minus_20_samples_to_end"
            if include_from_first_capture
            else "complete_episode"
        ),
        "first_capture_transition_index": first_capture_index,
        "termination_reason": metadata.get("termination_reason", "unknown"),
        "reward_sum": float(np.sum(arrays["rewards"], dtype=np.float64)),
        "reward_min": float(np.min(arrays["rewards"])),
        "reward_max": float(np.max(arrays["rewards"])),
        "reward_component_sums": component_sums,
    }
    return arrays, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-xml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--good-stem", required=True)
    parser.add_argument("--good-copies", type=int, default=4)
    parser.add_argument("--stem", action="append", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.good_copies < 1:
        raise ValueError("--good-copies must be positive")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    semantics = V8Semantics.from_files(args.config, args.model_xml)
    episode_arrays = []
    summaries = []
    for stem in args.stem:
        path = args.input_dir / f"{stem}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        is_good = stem == args.good_stem
        arrays, summary = convert_episode(
            path,
            semantics,
            config,
            include_from_first_capture=not is_good,
        )
        copies = args.good_copies if is_good else 1
        for copy_index in range(copies):
            copied = {name: values.copy() for name, values in arrays.items()}
            copied["episodes"] = np.full(
                len(copied["rewards"]), f"{stem}_copy{copy_index + 1}"
            )
            episode_arrays.append(copied)
        summary["copies_in_dataset"] = copies
        summaries.append(summary)

    keys = episode_arrays[0].keys()
    dataset = {
        name: np.concatenate([episode[name] for episode in episode_arrays])
        for name in keys
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)
    manifest = {
        "format": "furuta_v20_hardware_replay_v1",
        "purpose": "hardware-informed critic learning; not behavior cloning",
        "dataset": str(args.output.resolve()),
        "dataset_sha256": sha256(args.output),
        "config": str(args.config.resolve()),
        "config_sha256": sha256(args.config),
        "model_xml": str(args.model_xml.resolve()),
        "model_xml_sha256": sha256(args.model_xml),
        "good_reference_episode": args.good_stem,
        "good_reference_copies": args.good_copies,
        "failure_episode_policy": "retain from 20 samples before first upright capture",
        "transition_count": int(len(dataset["rewards"])),
        "state_shape": list(dataset["states"].shape),
        "action_shape": list(dataset["actions"].shape),
        "all_finite": bool(
            all(
                np.isfinite(dataset[name]).all()
                for name in ("states", "actions", "rewards", "next_states")
            )
        ),
        "reward_state": "next hardware observation, matching FurutaEnv.step",
        "observation_definition": [
            "theta / radians(155)",
            "sin(policy_alpha)",
            "cos(policy_alpha)",
            "theta_dot / radians(400 per second)",
            "policy_alpha_dot / radians(800 per second)",
            "pending_command_observation",
        ],
        "episodes": summaries,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
