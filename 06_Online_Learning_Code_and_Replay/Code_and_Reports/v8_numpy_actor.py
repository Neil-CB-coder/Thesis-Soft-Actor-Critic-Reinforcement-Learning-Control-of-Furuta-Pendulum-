"""NumPy runtime for the complete V8 stochastic SAC actor."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class V8NumpyActor:
    def __init__(self, actor_path: Path, seed: int | None = None):
        with np.load(actor_path, allow_pickle=False) as archive:
            self.weights = {name: archive[name].copy() for name in archive.files}
        required = {
            "layer1_weight", "layer1_bias", "layer2_weight", "layer2_bias",
            "mean_weight", "mean_bias", "log_std_weight", "log_std_bias",
            "action_scale", "action_bias",
        }
        missing = required - set(self.weights)
        if missing:
            raise ValueError(f"Stochastic actor export is missing {sorted(missing)}")
        self.rng = np.random.default_rng(seed)

    def parameters(self, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (5,) or not np.isfinite(observation).all():
            raise ValueError("V8 observation must be one finite five-state vector")
        weights = self.weights
        hidden_1 = np.maximum(
            observation @ weights["layer1_weight"].T + weights["layer1_bias"],
            0.0,
        )
        hidden_2 = np.maximum(
            hidden_1 @ weights["layer2_weight"].T + weights["layer2_bias"],
            0.0,
        )
        mean = hidden_2 @ weights["mean_weight"].T + weights["mean_bias"]
        log_std = np.clip(
            hidden_2 @ weights["log_std_weight"].T + weights["log_std_bias"],
            -20.0,
            2.0,
        )
        return mean, log_std

    def deterministic_action(self, observation: np.ndarray) -> float:
        mean, _ = self.parameters(observation)
        value = (
            np.tanh(mean) * self.weights["action_scale"]
            + self.weights["action_bias"]
        )
        return float(value[0])

    def stochastic_action(self, observation: np.ndarray) -> tuple[float, float, float]:
        mean, log_std = self.parameters(observation)
        pre_tanh = self.rng.normal(mean, np.exp(log_std))
        value = (
            np.tanh(pre_tanh) * self.weights["action_scale"]
            + self.weights["action_bias"]
        )
        return float(value[0]), float(mean[0]), float(log_std[0])

