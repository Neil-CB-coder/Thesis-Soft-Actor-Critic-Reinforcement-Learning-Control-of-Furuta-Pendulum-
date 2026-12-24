"""Convert fresh V20 and V11 hardware trials into one seven-state replay dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


SAFETY_TERMINATIONS = {
    "software_theta_limit",
    "firmware_theta_limit",
    "firmware_fault",
    "encoder_fault",
    "watchdog",
    "serial_stale",
    "unexpected_disarm",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def wrapped(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def vector(text: str) -> np.ndarray:
    return np.asarray([float(item) for item in text.split()], dtype=np.float64)


def energy_constants(model_xml: Path) -> tuple[float, float]:
    root = ET.parse(model_xml).getroot()
    option = root.find("option")
    body = root.find(".//body[@name='pendulum']")
    if option is None or body is None:
        raise ValueError(f"Incomplete model XML: {model_xml}")
    joint = body.find("joint[@name='alpha']")
    inertial = body.find("inertial")
    if joint is None or inertial is None:
        raise ValueError(f"Pendulum joint/inertial missing: {model_xml}")
    gravity = float(np.linalg.norm(vector(option.attrib["gravity"])))
    axis = vector(joint.attrib["axis"])
    axis /= np.linalg.norm(axis)
    com = vector(inertial.attrib["pos"])
    diagonal = vector(inertial.attrib["diaginertia"])
    mass = float(inertial.attrib["mass"])
    perpendicular = com - float(np.dot(com, axis)) * axis
    hinge_inertia = float(np.dot(axis * axis, diagonal)) + mass * float(
        np.dot(perpendicular, perpendicular)
    )
    gravity_energy = mass * gravity * float(np.linalg.norm(perpendicular))
    if hinge_inertia <= 0.0 or gravity_energy <= 0.0:
        raise ValueError(f"Invalid energy constants: {model_xml}")
    return hinge_inertia, gravity_energy


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError(f"At least two samples are required: {path}")
    return rows


def physical_state(row: dict[str, str]) -> tuple[float, float, float, float]:
    sign = float(row.get("policy_alpha_sign") or 1.0)
    alpha = float(row.get("policy_alpha_rad") or sign * float(row["alpha_rad"]))
    alpha_dot = float(
        row.get("policy_alpha_dot_rad_s")
        or sign * float(row["alpha_dot_rad_s"])
    )
    return (
        float(row["theta_rad"]),
        wrapped(alpha),
        float(row["theta_dot_rad_s"]),
        alpha_dot,
    )


def base_observation(row: dict[str, str], environment: dict) -> list[float]:
    theta, alpha, theta_dot, alpha_dot = physical_state(row)
    return [
        theta / math.radians(float(environment["observation_theta_scale_deg"])),
        math.sin(alpha),
        math.cos(alpha),
        theta_dot / math.radians(float(environment["theta_velocity_scale_deg_s"])),
        alpha_dot / math.radians(float(environment["alpha_velocity_scale_deg_s"])),
    ]


def v20_observation(
    rows: list[dict[str, str]], index: int, environment: dict
) -> np.ndarray:
    current_pending = float(rows[index].get("pending_command_observation") or 0.0)
    older_pending = (
        float(rows[index - 1].get("pending_command_observation") or 0.0)
        if index > 0
        else 0.0
    )
    return np.asarray(
        base_observation(rows[index], environment)
        + [
            float(np.clip(older_pending, -1.0, 1.0)),
            float(np.clip(current_pending, -1.0, 1.0)),
        ],
        dtype=np.float32,
    )


def v11_observation(row: dict[str, str], environment: dict) -> np.ndarray:
    return np.asarray(
        base_observation(row, environment)
        + [
            float(np.clip(float(row.get("pending_command_1") or 0.0), -1.0, 1.0)),
            float(np.clip(float(row.get("pending_command_2") or 0.0), -1.0, 1.0)),
        ],
        dtype=np.float32,
    )


def requested_action(row: dict[str, str]) -> float:
    for name in ("command_action", "policy_action"):
        if row.get(name) not in (None, ""):
            return float(np.clip(float(row[name]), -1.0, 1.0))
    return float(np.clip(float(row["requested_pwm"]) / 255.0, -1.0, 1.0))


def v11_reward(
    next_row: dict[str, str],
    action: float,
    previous_action: float,
    environment: dict,
    energy: tuple[float, float],
    safety_terminal: bool,
) -> float:
    theta, alpha, theta_dot, alpha_dot = physical_state(next_row)
    weights = {name: float(value) for name, value in environment["reward_weights"].items()}
    alpha_error = wrapped(alpha)
    is_upright = abs(alpha_error) <= math.radians(10.0)
    is_stable = (
        is_upright
        and abs(alpha_dot) <= math.radians(20.0)
        and abs(theta) <= math.radians(float(environment["stable_theta_limit_deg"]))
        and abs(theta_dot) <= math.radians(float(environment["stable_theta_dot_deg_s"]))
    )
    hinge_inertia, gravity_energy = energy
    normalized_energy = math.cos(alpha) + 0.5 * hinge_inertia * alpha_dot**2 / gravity_energy
    capture_angle = math.radians(float(environment["capture_angle_deg"]))
    capture_proximity = max(0.0, 1.0 - abs(alpha_error) / capture_angle) ** 2
    guard = math.radians(float(environment["theta_guard_deg"]))
    limit = math.radians(float(environment["theta_limit_deg"]))
    guard_penalty = 0.0
    if guard < limit:
        guard_penalty = float(environment["theta_guard_penalty_weight"]) * (
            max(abs(theta) - guard, 0.0) / (limit - guard)
        ) ** 2
    components = [
        weights["angle"] * (1.0 - abs(alpha_error) / math.pi),
        weights["energy"] * math.exp(-abs(normalized_energy - 1.0)),
        weights["upright_bonus"] if is_upright else 0.0,
        weights["stable_bonus"] if is_stable else 0.0,
        -weights["theta"] * theta**2,
        -weights["theta_dot"] * theta_dot**2,
        -weights["alpha_dot"] * alpha_dot**2,
        -weights["action"] * action**2,
        -weights["capture_alpha_dot"] * capture_proximity * alpha_dot**2,
        -weights["capture_theta"] * capture_proximity * theta**2,
        -weights["capture_theta_dot"] * capture_proximity * theta_dot**2,
        -weights["capture_action"] * capture_proximity * action**2,
        -weights["action_delta"] * (action - previous_action) ** 2,
        -guard_penalty,
        -float(environment["theta_limit_penalty"]) if safety_terminal else 0.0,
    ]
    return float(sum(components))


def convert_episode(
    csv_path: Path,
    condition: str,
    source_schema: str,
    environment: dict,
    energy: tuple[float, float],
) -> tuple[dict[str, np.ndarray], dict]:
    rows = read_rows(csv_path)
    metadata_path = csv_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    termination = metadata.get("termination_reason", "unknown")
    safety_termination = termination in SAFETY_TERMINATIONS
    count = len(rows) - 1
    states = np.empty((count, 7), dtype=np.float32)
    next_states = np.empty((count, 7), dtype=np.float32)
    actions = np.empty((count, 1), dtype=np.float32)
    rewards = np.empty(count, dtype=np.float32)
    dones = np.zeros(count, dtype=np.bool_)
    previous_action = 0.0
    for index in range(count):
        if source_schema == "v20_six_state_one_delay":
            states[index] = v20_observation(rows, index, environment)
            next_states[index] = v20_observation(rows, index + 1, environment)
        elif source_schema == "v11_seven_state_two_delay":
            states[index] = v11_observation(rows[index], environment)
            next_states[index] = v11_observation(rows[index + 1], environment)
        else:
            raise ValueError(f"Unknown source schema: {source_schema}")
        action = requested_action(rows[index])
        terminal = safety_termination and index == count - 1
        actions[index, 0] = action
        rewards[index] = v11_reward(
            rows[index + 1], action, previous_action, environment, energy, terminal
        )
        dones[index] = terminal
        previous_action = action
    arrays = {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "next_states": next_states,
        "dones": dones,
        "conditions": np.full(count, condition),
        "episodes": np.full(count, csv_path.stem),
        "sample_indices": np.arange(count, dtype=np.int32),
    }
    summary = {
        "csv": str(csv_path.resolve()),
        "csv_sha256": sha256(csv_path),
        "json": str(metadata_path.resolve()),
        "json_sha256": sha256(metadata_path),
        "condition": condition,
        "source_schema": source_schema,
        "samples": len(rows),
        "transitions": count,
        "termination_reason": termination,
        "terminal_transitions": int(dones.sum()),
        "reward_mean": float(rewards.mean()),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
    }
    return arrays, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v20-dir", type=Path, required=True)
    parser.add_argument("--v11-dir", type=Path, required=True)
    parser.add_argument("--v11-config", type=Path, required=True)
    parser.add_argument("--v20-model", type=Path, required=True)
    parser.add_argument("--v11-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.v11_config.read_text(encoding="utf-8"))
    environment = config["environment"]
    if int(environment["command_queue_observation_steps"]) != 2:
        raise ValueError("The retention schema requires the V11 two-command queue")
    episodes = []
    summaries = []
    specifications = [
        (args.v20_dir, "unweighted_v20", "v20_six_state_one_delay", energy_constants(args.v20_model)),
        (args.v11_dir, "weighted_v11", "v11_seven_state_two_delay", energy_constants(args.v11_model)),
    ]
    for directory, condition, schema, energy in specifications:
        paths = sorted(directory.glob("commissioning_*.csv"))
        if len(paths) != 10:
            raise ValueError(f"Expected 10 {condition} CSV files, found {len(paths)}")
        for path in paths:
            arrays, summary = convert_episode(
                path, condition, schema, environment, energy
            )
            episodes.append(arrays)
            summaries.append(summary)
    keys = episodes[0].keys()
    dataset = {
        key: np.concatenate([episode[key] for episode in episodes]) for key in keys
    }
    for name in ("states", "actions", "rewards", "next_states"):
        if not np.isfinite(dataset[name]).all():
            raise ValueError(f"Non-finite replay values: {name}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)
    condition_counts = {
        str(label): int(np.sum(dataset["conditions"] == label))
        for label in np.unique(dataset["conditions"])
    }
    manifest = {
        "format": "furuta_v20_v11_retained_hardware_replay_v1",
        "status": "PASS",
        "purpose": "homogeneous condition-aware SAC replay; no actor update",
        "dataset": str(args.output.resolve()),
        "dataset_sha256": sha256(args.output),
        "transition_count": int(len(dataset["rewards"])),
        "condition_counts": condition_counts,
        "state_shape": list(dataset["states"].shape),
        "action_shape": list(dataset["actions"].shape),
        "all_finite": True,
        "observation_definition": [
            "theta / radians(155)",
            "sin(policy_alpha)",
            "cos(policy_alpha)",
            "theta_dot / radians(400 per second)",
            "policy_alpha_dot / radians(800 per second)",
            "pending_command_1",
            "pending_command_2",
        ],
        "v20_schema_adapter": {
            "pending_command_1": "previous row pending_command_observation; zero for first sample",
            "pending_command_2": "current row pending_command_observation",
            "rationale": "embed the one-step V20 queue in the V11 two-step observation without discarding command history",
        },
        "reward_definition": {
            "weights_and_thresholds": str(args.v11_config.resolve()),
            "weights_and_thresholds_sha256": sha256(args.v11_config),
            "common_policy": "V11 reward weights and stable/guard thresholds for both conditions",
            "energy_normalization": "condition-specific XML inertia and gravitational energy",
            "v20_model": str(args.v20_model.resolve()),
            "v20_model_sha256": sha256(args.v20_model),
            "v11_model": str(args.v11_model.resolve()),
            "v11_model_sha256": sha256(args.v11_model),
        },
        "episodes": summaries,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
