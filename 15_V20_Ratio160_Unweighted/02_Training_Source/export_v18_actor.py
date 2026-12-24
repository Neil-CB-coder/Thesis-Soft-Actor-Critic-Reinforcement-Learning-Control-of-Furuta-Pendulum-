"""Export the selected V18 PyTorch actor to the NumPy RPi deployment format."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numpy_action(weights: dict[str, np.ndarray], observation: np.ndarray) -> np.ndarray:
    hidden_1 = np.maximum(
        observation @ weights["layer1_weight"].T + weights["layer1_bias"], 0.0
    )
    hidden_2 = np.maximum(
        hidden_1 @ weights["layer2_weight"].T + weights["layer2_bias"], 0.0
    )
    mean = hidden_2 @ weights["mean_weight"].T + weights["mean_bias"]
    return np.tanh(mean) * weights["action_scale"] + weights["action_bias"]


def torch_action(state: dict[str, torch.Tensor], observation: torch.Tensor) -> torch.Tensor:
    hidden_1 = torch.relu(
        observation @ state["feature_network.0.weight"].T
        + state["feature_network.0.bias"]
    )
    hidden_2 = torch.relu(
        hidden_1 @ state["feature_network.2.weight"].T
        + state["feature_network.2.bias"]
    )
    mean = hidden_2 @ state["mean_layer.weight"].T + state["mean_layer.bias"]
    return torch.tanh(mean) * state["action_scale"] + state["action_bias"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_npz", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument(
        "--controller-version",
        default="V18",
        help="Controller identity recorded in the exported metadata.",
    )
    parser.add_argument(
        "--selection-status",
        default=(
            "simulation-selected at 200k from 50 nominal and 50 fully randomized "
            "trials; staged hardware validation pending"
        ),
        help="Selection rationale recorded in the deployment metadata.",
    )
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["agent"]["actor"]
    config = checkpoint["config"]
    environment = config["environment"]

    mapping = {
        "layer1_weight": "feature_network.0.weight",
        "layer1_bias": "feature_network.0.bias",
        "layer2_weight": "feature_network.2.weight",
        "layer2_bias": "feature_network.2.bias",
        "mean_weight": "mean_layer.weight",
        "mean_bias": "mean_layer.bias",
        "action_scale": "action_scale",
        "action_bias": "action_bias",
    }
    weights = {
        destination: state[source].detach().cpu().numpy().astype(np.float32)
        for destination, source in mapping.items()
    }

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_npz, **weights)

    state_dim = int(state["feature_network.0.weight"].shape[1])
    if state_dim < 5:
        raise RuntimeError(f"Actor observation size {state_dim} is smaller than 5")
    generator = np.random.default_rng(20261109)
    observations = generator.uniform(-1.0, 1.0, size=(1024, state_dim)).astype(
        np.float32
    )
    torch_result = torch_action(state, torch.from_numpy(observations)).detach().numpy()
    numpy_result = numpy_action(weights, observations)
    max_error = float(np.max(np.abs(torch_result - numpy_result)))
    if max_error > 1e-5:
        raise RuntimeError(f"Export validation failed: maximum action error {max_error}")

    downward_observation = np.zeros((1, state_dim), dtype=np.float32)
    downward_observation[0, 2] = -1.0
    downward_action = float(numpy_action(weights, downward_observation)[0, 0])

    metadata = {
        "format": "furuta_v18_observation_aware_deterministic_actor_numpy_v1",
        "controller_version": args.controller_version,
        "checkpoint_step": int(checkpoint["global_step"]),
        "source_run": config["run_name"],
        "source_checkpoint": args.checkpoint.name,
        "selection_status": args.selection_status,
        "state_order": [
            "theta_over_limit",
            "sin_alpha",
            "cos_alpha",
            "theta_dot_over_scale",
            "alpha_dot_over_scale",
        ] + [
            f"pending_command_{index + 1}"
            for index in range(state_dim - 5)
        ],
        "observation_size": state_dim,
        "command_queue_observation_steps": int(
            environment.get("command_queue_observation_steps", 0)
        ),
        "theta_limit_deg": float(environment["observation_theta_scale_deg"]),
        "theta_velocity_scale_deg_s": float(environment["theta_velocity_scale_deg_s"]),
        "alpha_velocity_scale_deg_s": float(environment["alpha_velocity_scale_deg_s"]),
        "theta_guard_deg": float(environment["theta_guard_deg"]),
        "encoder_counts_per_revolution": int(
            environment["encoder_counts_per_revolution"]
        ),
        "velocity_filter_cutoff_hz": float(
            environment["velocity_filter_cutoff_hz"]
        ),
        "nominal_command_delay_steps": int(
            environment["nominal_command_delay_steps"]
        ),
        "downward_policy_action": downward_action,
        "export_validation_max_abs_action_error": max_error,
        "source_checkpoint_sha256": sha256(args.checkpoint),
    }
    args.output_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    metadata["exported_npz_sha256"] = sha256(args.output_npz)
    args.output_json.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
