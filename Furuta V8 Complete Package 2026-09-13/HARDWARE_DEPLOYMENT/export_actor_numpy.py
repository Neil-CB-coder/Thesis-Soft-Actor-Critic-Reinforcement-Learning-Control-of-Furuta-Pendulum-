"""Export the deterministic V8 SAC actor as small NumPy arrays for Raspberry Pi."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def deterministic_numpy(weights, observation):
    hidden_1 = np.maximum(
        observation @ weights["layer1_weight"].T + weights["layer1_bias"], 0.0
    )
    hidden_2 = np.maximum(
        hidden_1 @ weights["layer2_weight"].T + weights["layer2_bias"], 0.0
    )
    mean = hidden_2 @ weights["mean_weight"].T + weights["mean_bias"]
    return np.tanh(mean) * weights["action_scale"] + weights["action_bias"]


def main():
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **weights)

    config = checkpoint["config"]
    metadata = {
        "format": "furuta_v8_deterministic_actor_numpy_v1",
        "checkpoint_step": int(checkpoint["global_step"]),
        "state_order": [
            "theta_over_limit", "sin_alpha", "cos_alpha",
            "theta_dot_over_scale", "alpha_dot_over_scale"
        ],
        "theta_limit_deg": float(config["environment"]["theta_limit_deg"]),
        "theta_velocity_scale_deg_s": float(
            config["environment"].get("theta_velocity_scale_deg_s", 400.0)
        ),
        "alpha_velocity_scale_deg_s": float(
            config["environment"].get("alpha_velocity_scale_deg_s", 800.0)
        ),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    downward = np.asarray([0.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float32)
    action = deterministic_numpy(weights, downward)
    if not np.isfinite(action).all() or action.shape != (1,):
        raise RuntimeError(f"Export validation failed: {action}")
    print(json.dumps({
        "status": "PASS",
        "output": str(args.output),
        "bytes": args.output.stat().st_size,
        "checkpoint_step": metadata["checkpoint_step"],
        "downward_action": float(action[0]),
        "downward_pwm": float(action[0] * 255.0),
    }, indent=2))


if __name__ == "__main__":
    main()
