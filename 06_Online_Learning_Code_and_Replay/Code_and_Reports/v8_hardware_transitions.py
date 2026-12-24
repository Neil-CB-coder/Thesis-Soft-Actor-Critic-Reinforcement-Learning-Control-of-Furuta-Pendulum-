"""Convert V8 Raspberry Pi commissioning logs into SAC replay transitions.

The converter deliberately has no MuJoCo or PyTorch dependency.  It reconstructs
the five-state V8 observation and reward directly from the frozen training
configuration and the physical constants in the frozen MuJoCo XML.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
import math
from pathlib import Path
from typing import Iterable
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


def _vector(text: str) -> np.ndarray:
    return np.asarray([float(value) for value in text.split()], dtype=np.float64)


def _wrapped(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _as_float(row: dict[str, str], name: str) -> float:
    value = row.get(name)
    if value is None or value == "":
        raise ValueError(f"Missing numeric column {name!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite {name!r}: {value!r}")
    return number


def _as_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class V8Semantics:
    theta_limit_rad: float
    theta_guard_rad: float
    theta_limit_penalty: float
    theta_guard_penalty_weight: float
    theta_velocity_scale_rad_s: float
    alpha_velocity_scale_rad_s: float
    reward_weights: dict[str, float]
    pendulum_hinge_inertia: float
    pendulum_gravity_energy: float
    upright_angle_rad: float = math.radians(10.0)
    stable_alpha_dot_rad_s: float = math.radians(20.0)

    @classmethod
    def from_files(cls, training_config: Path, model_xml: Path) -> "V8Semantics":
        config = json.loads(Path(training_config).read_text(encoding="utf-8"))
        environment = config["environment"]

        root = ET.parse(model_xml).getroot()
        option = root.find("option")
        if option is None or "gravity" not in option.attrib:
            raise ValueError("Model XML has no gravity option")
        gravity = float(np.linalg.norm(_vector(option.attrib["gravity"])))

        body = root.find(".//body[@name='pendulum']")
        if body is None:
            raise ValueError("Model XML has no pendulum body")
        joint = body.find("joint[@name='alpha']")
        inertial = body.find("inertial")
        if joint is None or inertial is None:
            raise ValueError("Pendulum body needs alpha joint and inertial data")

        axis = _vector(joint.attrib["axis"])
        axis /= np.linalg.norm(axis)
        com = _vector(inertial.attrib["pos"])
        diagonal = _vector(inertial.attrib["diaginertia"])
        mass = float(inertial.attrib["mass"])
        perpendicular_com = com - float(np.dot(com, axis)) * axis
        inertia_about_com = float(np.dot(axis * axis, diagonal))
        hinge_inertia = inertia_about_com + mass * float(
            np.dot(perpendicular_com, perpendicular_com)
        )
        gravity_energy = mass * gravity * float(np.linalg.norm(perpendicular_com))
        if hinge_inertia <= 0.0 or gravity_energy <= 0.0:
            raise ValueError("Invalid pendulum energy constants")

        weights = {
            name: float(value)
            for name, value in environment["reward_weights"].items()
        }
        return cls(
            theta_limit_rad=math.radians(float(environment["theta_limit_deg"])),
            theta_guard_rad=math.radians(float(environment["theta_guard_deg"])),
            theta_limit_penalty=float(environment["theta_limit_penalty"]),
            theta_guard_penalty_weight=float(
                environment["theta_guard_penalty_weight"]
            ),
            theta_velocity_scale_rad_s=math.radians(
                float(environment["theta_velocity_scale_deg_s"])
            ),
            alpha_velocity_scale_rad_s=math.radians(
                float(environment["alpha_velocity_scale_deg_s"])
            ),
            reward_weights=weights,
            pendulum_hinge_inertia=hinge_inertia,
            pendulum_gravity_energy=gravity_energy,
        )

    def physical_state(self, row: dict[str, str]) -> np.ndarray:
        sign = float(row.get("policy_alpha_sign") or 1.0)
        alpha = (
            _as_float(row, "policy_alpha_rad")
            if row.get("policy_alpha_rad") not in (None, "")
            else sign * _as_float(row, "alpha_rad")
        )
        alpha_dot = (
            _as_float(row, "policy_alpha_dot_rad_s")
            if row.get("policy_alpha_dot_rad_s") not in (None, "")
            else sign * _as_float(row, "alpha_dot_rad_s")
        )
        return np.asarray(
            [
                _as_float(row, "theta_rad"),
                _wrapped(alpha),
                _as_float(row, "theta_dot_rad_s"),
                alpha_dot,
            ],
            dtype=np.float64,
        )

    def observation(self, row: dict[str, str]) -> np.ndarray:
        theta, alpha, theta_dot, alpha_dot = self.physical_state(row)
        return np.asarray(
            [
                theta / self.theta_limit_rad,
                math.sin(alpha),
                math.cos(alpha),
                theta_dot / self.theta_velocity_scale_rad_s,
                alpha_dot / self.alpha_velocity_scale_rad_s,
            ],
            dtype=np.float32,
        )

    def theta_guard_penalty(
        self,
        theta: float,
        guard_rad: float | None = None,
        limit_rad: float | None = None,
    ) -> float:
        guard_rad = self.theta_guard_rad if guard_rad is None else float(guard_rad)
        limit_rad = self.theta_limit_rad if limit_rad is None else float(limit_rad)
        if (
            self.theta_guard_penalty_weight <= 0.0
            or guard_rad >= limit_rad
        ):
            return 0.0
        excess = max(abs(theta) - guard_rad, 0.0)
        normalized = excess / (limit_rad - guard_rad)
        return self.theta_guard_penalty_weight * normalized**2

    def reward_from_physical_state(
        self,
        theta: float,
        alpha: float,
        theta_dot: float,
        alpha_dot: float,
        action_value: float,
        safety_terminal: bool = False,
        theta_guard_deg: float | None = None,
        theta_guard_limit_deg: float | None = None,
        upright_theta_center_weight: float = 0.0,
        upright_theta_center_sigma_deg: float = 20.0,
        upright_theta_center_limit_deg: float = 100.0,
    ) -> tuple[float, dict[str, float]]:
        """Evaluate V8 reward, optionally overriding only the theta guard envelope."""
        guard_rad = (
            self.theta_guard_rad
            if theta_guard_deg is None
            else math.radians(float(theta_guard_deg))
        )
        guard_limit_rad = (
            self.theta_limit_rad
            if theta_guard_limit_deg is None
            else math.radians(float(theta_guard_limit_deg))
        )
        if not 0.0 <= guard_rad < guard_limit_rad:
            raise ValueError("theta guard must satisfy 0 <= guard < limit")
        if upright_theta_center_weight < 0.0:
            raise ValueError("upright theta center weight must be nonnegative")
        if upright_theta_center_sigma_deg <= 0.0:
            raise ValueError("upright theta center sigma must be positive")
        if upright_theta_center_limit_deg <= 0.0:
            raise ValueError("upright theta center limit must be positive")
        alpha_error = _wrapped(alpha)
        is_upright = abs(alpha_error) <= self.upright_angle_rad
        is_stable = is_upright and abs(alpha_dot) <= self.stable_alpha_dot_rad_s
        angle_score = 1.0 - abs(alpha_error) / math.pi
        normalized_energy = (
            math.cos(alpha)
            + 0.5
            * self.pendulum_hinge_inertia
            * alpha_dot**2
            / self.pendulum_gravity_energy
        )
        energy_score = math.exp(-abs(normalized_energy - 1.0))
        weights = self.reward_weights
        upright_center_gate = math.exp(
            -0.5
            * (alpha_error / math.radians(upright_theta_center_sigma_deg)) ** 2
        )
        normalized_hardware_theta = theta / math.radians(
            upright_theta_center_limit_deg
        )
        components = {
            "angle": weights["angle"] * angle_score,
            "energy": weights["energy"] * energy_score,
            "upright_bonus": weights["upright_bonus"] if is_upright else 0.0,
            "stable_bonus": weights["stable_bonus"] if is_stable else 0.0,
            "theta": -weights["theta"] * theta**2,
            "theta_dot": -weights["theta_dot"] * theta_dot**2,
            "alpha_dot": -weights["alpha_dot"] * alpha_dot**2,
            "action": -weights["action"] * action_value**2,
            "theta_guard": -self.theta_guard_penalty(
                theta, guard_rad=guard_rad, limit_rad=guard_limit_rad
            ),
            "upright_theta_center": (
                -upright_theta_center_weight
                * upright_center_gate
                * normalized_hardware_theta**2
            ),
            "terminal": -self.theta_limit_penalty if safety_terminal else 0.0,
        }
        return float(sum(components.values())), components

    def reward_from_observation(
        self,
        observation: np.ndarray,
        action_value: float,
        safety_terminal: bool = False,
        theta_guard_deg: float | None = None,
        theta_guard_limit_deg: float | None = None,
        upright_theta_center_weight: float = 0.0,
        upright_theta_center_sigma_deg: float = 20.0,
        upright_theta_center_limit_deg: float = 100.0,
    ) -> tuple[float, dict[str, float]]:
        """Reconstruct physical state from a stored five-state V8 observation."""
        observation = np.asarray(observation, dtype=np.float64)
        if observation.shape != (5,) or not np.isfinite(observation).all():
            raise ValueError("Expected one finite five-state observation")
        theta = float(observation[0] * self.theta_limit_rad)
        alpha = math.atan2(float(observation[1]), float(observation[2]))
        theta_dot = float(observation[3] * self.theta_velocity_scale_rad_s)
        alpha_dot = float(observation[4] * self.alpha_velocity_scale_rad_s)
        return self.reward_from_physical_state(
            theta,
            alpha,
            theta_dot,
            alpha_dot,
            action_value,
            safety_terminal=safety_terminal,
            theta_guard_deg=theta_guard_deg,
            theta_guard_limit_deg=theta_guard_limit_deg,
            upright_theta_center_weight=upright_theta_center_weight,
            upright_theta_center_sigma_deg=upright_theta_center_sigma_deg,
            upright_theta_center_limit_deg=upright_theta_center_limit_deg,
        )

    def reward(
        self,
        next_row: dict[str, str],
        action_value: float,
        safety_terminal: bool = False,
    ) -> tuple[float, dict[str, float]]:
        theta, alpha, theta_dot, alpha_dot = self.physical_state(next_row)
        return self.reward_from_physical_state(
            theta,
            alpha,
            theta_dot,
            alpha_dot,
            action_value,
            safety_terminal=safety_terminal,
        )


def read_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError(f"{path} needs at least two samples")
    return rows


def companion_metadata(path: Path) -> dict:
    metadata_path = Path(path).with_suffix(".json")
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _action(row: dict[str, str]) -> float:
    for name in ("command_action", "policy_action"):
        if row.get(name) not in (None, ""):
            return float(np.clip(_as_float(row, name), -1.0, 1.0))
    if row.get("requested_pwm") not in (None, ""):
        return float(np.clip(_as_float(row, "requested_pwm") / 255.0, -1.0, 1.0))
    raise ValueError("No command_action, policy_action, or requested_pwm column")


def _transition_action(
    current: dict[str, str], following: dict[str, str]
) -> tuple[float, bool]:
    """Use the command unless the next sample proves it was not applied."""
    commanded = _action(current)
    if (
        current.get("requested_pwm") not in (None, "")
        and following.get("applied_pwm") not in (None, "")
    ):
        requested_pwm = _as_float(current, "requested_pwm")
        applied_pwm = _as_float(following, "applied_pwm")
        if applied_pwm != requested_pwm:
            return float(np.clip(applied_pwm / 255.0, -1.0, 1.0)), True
    return commanded, False


def convert_episode(
    path: Path,
    semantics: V8Semantics,
    condition: str,
    assumed_termination_reason: str | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path)
    rows = read_rows(path)
    metadata = companion_metadata(path)
    termination_reason = metadata.get("termination_reason")
    termination_source = "metadata"
    if not termination_reason:
        termination_reason = assumed_termination_reason or "unknown"
        termination_source = "assumed" if assumed_termination_reason else "unknown"
    safety_terminal = termination_reason in SAFETY_TERMINATIONS
    terminal_observation_logged = bool(
        rows[-1].get("terminal_event") not in (None, "")
        and _as_bool(rows[-1]["terminal_event"])
    )

    count = len(rows) - 1
    states = np.empty((count, 5), dtype=np.float32)
    actions = np.empty((count, 1), dtype=np.float32)
    rewards = np.empty(count, dtype=np.float32)
    next_states = np.empty((count, 5), dtype=np.float32)
    dones = np.zeros(count, dtype=np.bool_)
    terminal_surrogates = np.zeros(count, dtype=np.bool_)
    requested_applied_errors: list[float] = []
    actual_action_substitutions = 0

    for index in range(count):
        current = rows[index]
        following = rows[index + 1]
        action, substituted = _transition_action(current, following)
        actual_action_substitutions += int(substituted)
        terminal = safety_terminal and index == count - 1
        reward, _ = semantics.reward(following, action, safety_terminal=terminal)
        states[index] = semantics.observation(current)
        actions[index, 0] = action
        rewards[index] = reward
        next_states[index] = semantics.observation(following)
        dones[index] = terminal
        terminal_surrogates[index] = terminal and not terminal_observation_logged
        if (
            current.get("requested_pwm") not in (None, "")
            and following.get("applied_pwm") not in (None, "")
        ):
            requested_applied_errors.append(
                _as_float(following, "applied_pwm")
                - _as_float(current, "requested_pwm")
            )

    arrays = {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "next_states": next_states,
        "dones": dones,
        "terminal_surrogates": terminal_surrogates,
        "conditions": np.full(count, condition, dtype=f"<U{max(1, len(condition))}"),
        "episodes": np.full(count, path.stem, dtype=f"<U{max(1, len(path.stem))}"),
        "sample_indices": np.arange(count, dtype=np.int32),
    }
    errors = np.asarray(requested_applied_errors, dtype=np.float64)
    summary = {
        "file": str(path),
        "samples": len(rows),
        "transitions": count,
        "condition": condition,
        "termination_reason": termination_reason,
        "termination_source": termination_source,
        "safety_terminal": safety_terminal,
        "terminal_surrogate_count": int(terminal_surrogates.sum()),
        "terminal_observation_missing": bool(
            safety_terminal and not terminal_observation_logged
        ),
        "finite": bool(
            all(np.isfinite(value).all() for value in (
                states, actions, rewards, next_states
            ))
        ),
        "requested_to_next_applied_checks": int(errors.size),
        "requested_to_next_applied_exact_pct": (
            float(100.0 * np.mean(errors == 0.0)) if errors.size else None
        ),
        "requested_to_next_applied_max_abs_pwm_error": (
            float(np.max(np.abs(errors))) if errors.size else None
        ),
        "actual_applied_action_substitution_count": actual_action_substitutions,
        "reward_sum": float(rewards.sum(dtype=np.float64)),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
    }
    return arrays, summary


def concatenate_episodes(episodes: Iterable[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    episodes = list(episodes)
    if not episodes:
        raise ValueError("No episodes to concatenate")
    keys = set(episodes[0])
    if any(set(item) != keys for item in episodes[1:]):
        raise ValueError("Episode array fields do not match")
    return {name: np.concatenate([item[name] for item in episodes]) for name in keys}

