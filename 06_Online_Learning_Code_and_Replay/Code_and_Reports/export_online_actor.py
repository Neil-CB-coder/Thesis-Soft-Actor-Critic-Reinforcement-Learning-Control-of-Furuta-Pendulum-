"""Export both SAC policy heads for deterministic evaluation and online exploration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def forward(weights: dict[str, np.ndarray], observation: np.ndarray):
    hidden_1 = np.maximum(
        observation @ weights["layer1_weight"].T + weights["layer1_bias"], 0.0
    )
    hidden_2 = np.maximum(
        hidden_1 @ weights["layer2_weight"].T + weights["layer2_bias"], 0.0
    )
    mean = hidden_2 @ weights["mean_weight"].T + weights["mean_bias"]
    log_std = np.clip(
        hidden_2 @ weights["log_std_weight"].T + weights["log_std_bias"],
        -20.0,
        2.0,
    )
    deterministic = (
        np.tanh(mean) * weights["action_scale"] + weights["action_bias"]
    )
    return mean, log_std, deterministic


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-label", default="v8_step260000_offline_seed")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = checkpoint["agent"]["actor"]
    weights = {
        "layer1_weight": actor["feature_network.0.weight"].numpy(),
        "layer1_bias": actor["feature_network.0.bias"].numpy(),
        "layer2_weight": actor["feature_network.2.weight"].numpy(),
        "layer2_bias": actor["feature_network.2.bias"].numpy(),
        "mean_weight": actor["mean_layer.weight"].numpy(),
        "mean_bias": actor["mean_layer.bias"].numpy(),
        "log_std_weight": actor["log_std_layer.weight"].numpy(),
        "log_std_bias": actor["log_std_layer.bias"].numpy(),
        "action_scale": actor["action_scale"].numpy(),
        "action_bias": actor["action_bias"].numpy(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **weights)

    config = checkpoint["config"]
    environment = config["environment"]
    checkpoint_step = int(
        checkpoint.get(
            "global_step",
            checkpoint.get("source_global_step", 0)
            + checkpoint.get("online_update_count", 0),
        )
    )
    checkpoint_episode = int(
        checkpoint.get("episode", checkpoint.get("source_episode", 0))
    )
    downward = np.asarray([0.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float32)
    mean, log_std, action = forward(weights, downward)
    if not all(np.isfinite(value).all() for value in (mean, log_std, action)):
        raise RuntimeError("Export generated non-finite policy output")
    metadata = {
        "format": "furuta_v8_stochastic_actor_numpy_v2",
        "source_label": args.source_label,
        "source_checkpoint": str(args.checkpoint),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_step": checkpoint_step,
        "checkpoint_episode": checkpoint_episode,
        "online_update_count": int(checkpoint.get("online_update_count", 0)),
        "state_order": [
            "theta_over_limit",
            "sin_alpha",
            "cos_alpha",
            "theta_dot_over_scale",
            "alpha_dot_over_scale",
        ],
        "theta_limit_deg": float(environment["theta_limit_deg"]),
        "theta_velocity_scale_deg_s": float(
            environment["theta_velocity_scale_deg_s"]
        ),
        "alpha_velocity_scale_deg_s": float(
            environment["alpha_velocity_scale_deg_s"]
        ),
        "supports_deterministic_mean": True,
        "supports_stochastic_sample": True,
        "log_std_clip": [-20.0, 2.0],
        "downward_mean_pre_tanh": float(mean[0]),
        "downward_log_std": float(log_std[0]),
        "downward_deterministic_action": float(action[0]),
    }
    metadata["actor_sha256"] = sha256(args.output)
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "PASS", **metadata}, indent=2))


if __name__ == "__main__":
    main()

