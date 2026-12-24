"""Build a staged RPi deployment package for an experimental retention actor."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def numpy_forward(weights, observation):
    hidden = np.maximum(observation @ weights["layer1_weight"].T + weights["layer1_bias"], 0.0)
    hidden = np.maximum(hidden @ weights["layer2_weight"].T + weights["layer2_bias"], 0.0)
    mean = hidden @ weights["mean_weight"].T + weights["mean_bias"]
    return np.tanh(mean) * weights["action_scale"] + weights["action_bias"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--v11-template", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    template = args.v11_template.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    package = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if package.get("format") != "furuta_v20_v11_targeted_upright_candidate_v1":
        raise ValueError("Expected the targeted upright retention checkpoint")
    if int(package.get("distillation_steps", -1)) != 1:
        raise ValueError("Only the selected one-step retention candidate is approved for packaging")
    actor = package["agent"]["actor"]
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
    if weights["layer1_weight"].shape != (256, 7):
        raise ValueError(f"Expected a (256, 7) input layer, got {weights['layer1_weight'].shape}")

    actor_name = "actor_retention_targeted_s0001.npz"
    actor_path = output / actor_name
    np.savez_compressed(actor_path, **weights)
    environment = package["config"]["environment"]
    metadata = {
        "format": "furuta_v11_delay_aware_deterministic_actor_numpy_v1",
        "policy_label": "RETENTION_TARGETED_S0001_EXPERIMENTAL",
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_step": int(package.get("source_global_step", 240000)),
        "retention_distillation_steps": 1,
        "state_order": [
            "theta_over_limit", "sin_alpha", "cos_alpha",
            "theta_dot_over_scale", "alpha_dot_over_scale",
            "pending_command_1", "pending_command_2",
        ],
        "theta_limit_deg": float(environment["theta_limit_deg"]),
        "observation_theta_scale_deg": float(environment["observation_theta_scale_deg"]),
        "theta_velocity_scale_deg_s": float(environment["theta_velocity_scale_deg_s"]),
        "alpha_velocity_scale_deg_s": float(environment["alpha_velocity_scale_deg_s"]),
        "nominal_command_delay_steps": 2,
        "command_queue_observation_steps": 2,
        "theta_guard_deg": float(environment["theta_guard_deg"]),
        "expanded_simulation_success_rate_pct": 100.0,
        "expanded_simulation_theta_limit_rate_pct": 0.0,
        "expanded_unweighted_upright_balance_mean_s": 7.648,
        "strict_8s_holding_gate_pass": False,
        "hardware_status": "experimental staged commissioning only",
    }
    metadata["actor_sha256"] = sha256(actor_path)
    actor_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Export parity: NumPy on the RPi must reproduce the PyTorch deterministic head.
    rng = np.random.default_rng(20261123)
    observations = rng.normal(size=(1000, 7)).astype(np.float32)
    numpy_actions = numpy_forward(weights, observations)
    with torch.no_grad():
        states = torch.as_tensor(observations)
        mean, _ = package_actor_forward(actor, states)
        torch_actions = torch.tanh(mean) * actor["action_scale"] + actor["action_bias"]
    max_error = float(np.max(np.abs(numpy_actions - torch_actions.numpy())))
    if max_error > 1e-5:
        raise AssertionError(f"NumPy/PyTorch export mismatch: {max_error}")

    controller_name = "rpi5_controller_retention.py"
    shutil.copy2(template / "rpi5_controller_v11.py", output / controller_name)
    shutil.copy2(template / "requirements-rpi5.txt", output / "requirements-rpi5.txt")
    config_files = sorted(template.glob("config_v11_*.json"))
    if len(config_files) != 4:
        raise ValueError("Expected four V11 staged commissioning configurations")
    for source in config_files:
        config = json.loads(source.read_text(encoding="utf-8"))
        config["actor_file"] = actor_name
        config["experimental_policy_label"] = "RETENTION_TARGETED_S0001"
        config["simulation_holding_gate_pass"] = False
        config["commissioning_note"] = "User elected experimental staged test despite 7.648 s < 8 s simulation holding gate"
        name = source.name.replace("config_v11_", "config_retention_")
        (output / name).write_text(json.dumps(config, indent=2), encoding="utf-8")

    readme = """# Experimental Retention RPi Package

This package contains the selected one-step V20/V11 retention candidate. It is **not a replacement** for V20 or V11. Expanded simulation achieved 100% capture and 0% theta-limit terminations, but unweighted upright mean balance was 7.648 s, below the predefined 8 s gate.

Use staged commissioning only: monitor, self-test, 100 PWM, 150 PWM, 200 PWM, then 255 PWM. Stop immediately for unexpected motion, encoder drift, repeated rotation, or theta-guard activation. Keep the existing universal Nano guard firmware unchanged.

The controller retains the V11 two-command delay observation and therefore requires the seven-state actor included here.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    validation = {
        "status": "PASS",
        "package_integrity": "PASS",
        "numpy_torch_max_abs_action_error": max_error,
        "actor_input_shape": list(weights["layer1_weight"].shape),
        "staged_config_count": len(config_files),
        "firmware_change_required": False,
        "strict_simulation_holding_gate_pass": False,
        "deployment_class": "experimental staged commissioning",
    }
    (output / "deployment_validation.json").write_text(
        json.dumps(validation, indent=2), encoding="utf-8"
    )

    manifest_path = output / "SHA256_MANIFEST.csv"
    files = sorted(path for path in output.iterdir() if path.is_file() and path != manifest_path)
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "bytes", "sha256"])
        for path in files:
            writer.writerow([path.name, path.stat().st_size, sha256(path)])
    print(json.dumps({
        "status": "PASS",
        "output": str(output),
        "actor": actor_name,
        "numpy_torch_max_abs_action_error": max_error,
        "files": len(files) + 1,
        "deployment_class": "experimental staged commissioning",
    }, indent=2))


def package_actor_forward(actor, states):
    hidden = torch.relu(torch.nn.functional.linear(
        states, actor["feature_network.0.weight"], actor["feature_network.0.bias"]
    ))
    hidden = torch.relu(torch.nn.functional.linear(
        hidden, actor["feature_network.2.weight"], actor["feature_network.2.bias"]
    ))
    mean = torch.nn.functional.linear(hidden, actor["mean_layer.weight"], actor["mean_layer.bias"])
    log_std = torch.nn.functional.linear(
        hidden, actor["log_std_layer.weight"], actor["log_std_layer.bias"]
    ).clamp(-20.0, 2.0)
    return mean, log_std


if __name__ == "__main__":
    main()
