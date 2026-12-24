"""Export and cross-check the deterministic V10 SAC actor for Raspberry Pi."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


STATE_ORDER = [
    "theta_over_limit",
    "sin_alpha",
    "cos_alpha",
    "theta_dot_over_scale",
    "alpha_dot_over_scale",
]


def numpy_action(weights: dict[str, np.ndarray], observation: np.ndarray) -> np.ndarray:
    hidden_1 = np.maximum(
        observation @ weights["layer1_weight"].T + weights["layer1_bias"], 0.0
    )
    hidden_2 = np.maximum(
        hidden_1 @ weights["layer2_weight"].T + weights["layer2_bias"], 0.0
    )
    mean = hidden_2 @ weights["mean_weight"].T + weights["mean_bias"]
    return np.tanh(mean) * weights["action_scale"] + weights["action_bias"]


def torch_action(actor: dict, observation: torch.Tensor) -> torch.Tensor:
    hidden_1 = torch.relu(
        observation @ actor["feature_network.0.weight"].T
        + actor["feature_network.0.bias"]
    )
    hidden_2 = torch.relu(
        hidden_1 @ actor["feature_network.2.weight"].T
        + actor["feature_network.2.bias"]
    )
    mean = hidden_2 @ actor["mean_layer.weight"].T + actor["mean_layer.bias"]
    return torch.tanh(mean) * actor["action_scale"] + actor["action_bias"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = checkpoint["agent"]["actor"]
    weights = {
        "layer1_weight": actor["feature_network.0.weight"].numpy(),
        "layer1_bias": actor["feature_network.0.bias"].numpy(),
        "layer2_weight": actor["feature_network.2.weight"].numpy(),
        "layer2_bias": actor["feature_network.2.bias"].numpy(),
        "mean_weight": actor["mean_layer.weight"].numpy(),
        "mean_bias": actor["mean_layer.bias"].numpy(),
        "action_scale": actor["action_scale"].numpy(),
        "action_bias": actor["action_bias"].numpy(),
    }

    generator = np.random.default_rng(20261006)
    observations = generator.uniform(-2.0, 2.0, size=(4096, 5)).astype(np.float32)
    expected = torch_action(actor, torch.from_numpy(observations)).numpy()
    exported = numpy_action(weights, observations)
    max_abs_error = float(np.max(np.abs(expected - exported)))
    # BLAS implementations may differ by a few float32 ULPs across PyTorch and NumPy.
    if max_abs_error > 2e-5:
        raise RuntimeError(f"NumPy actor mismatch: max absolute error {max_abs_error}")

    config = checkpoint["config"]
    environment = config["environment"]
    checkpoint_sha256 = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    metadata = {
        "format": "furuta_v10_deterministic_actor_numpy_v1",
        "policy": "single_sac",
        "checkpoint_step": int(checkpoint["global_step"]),
        "checkpoint_sha256": checkpoint_sha256,
        "training_run_name": config.get("run_name"),
        "state_order": STATE_ORDER,
        "theta_limit_deg": float(environment["theta_limit_deg"]),
        "theta_velocity_scale_deg_s": float(
            environment.get("theta_velocity_scale_deg_s", 400.0)
        ),
        "alpha_velocity_scale_deg_s": float(
            environment.get("alpha_velocity_scale_deg_s", 1600.0)
        ),
        "validation_observations": int(observations.shape[0]),
        "validation_max_abs_error": max_abs_error,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **weights)
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    downward = np.asarray([0.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float32)
    downward_action = float(numpy_action(weights, downward)[0])
    print(json.dumps({
        "status": "PASS",
        "output": str(args.output),
        "bytes": args.output.stat().st_size,
        "checkpoint_step": metadata["checkpoint_step"],
        "max_abs_error": max_abs_error,
        "downward_action": downward_action,
        "downward_pwm": downward_action * 255.0,
    }, indent=2))


if __name__ == "__main__":
    main()
