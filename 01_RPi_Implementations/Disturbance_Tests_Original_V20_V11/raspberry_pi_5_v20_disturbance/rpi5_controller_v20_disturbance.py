"""Guarded original-V20 commissioning with optional disturbance evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import select
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent


FAULT_NAMES = {
    0: "NONE",
    1: "WATCHDOG",
    2: "THETA_LIMIT",
    3: "ENCODER",
    4: "COMMAND",
    5: "START_POSE",
}


def wrap_count(delta: int) -> int:
    return (int(delta) + 2048) % 4096 - 2048


def wrap_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def resolve_from_root(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else HERE / path


def resolve_serial_port(configured_port: str) -> str:
    """Resolve one Nano USB serial device without guessing between multiple boards."""
    if configured_port.lower() != "auto":
        return configured_port

    by_id_root = Path("/dev/serial/by-id")
    by_id = sorted(by_id_root.glob("*")) if by_id_root.exists() else []
    if len(by_id) == 1:
        return str(by_id[0])
    if len(by_id) > 1:
        raise RuntimeError(
            "Multiple serial-by-id devices found; pass --port with the Nano device path."
        )

    candidates = sorted(Path("/dev").glob("ttyUSB*")) + sorted(
        Path("/dev").glob("ttyACM*")
    )
    if len(candidates) == 1:
        return str(candidates[0])
    if not candidates:
        raise RuntimeError(
            "No Nano USB serial device found. Connect the Nano and check /dev/serial/by-id/."
        )
    raise RuntimeError(
        "Multiple USB serial devices found; pass --port /dev/serial/by-id/<Nano>."
    )


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "firmware_id", "serial_port", "baud_rate", "control_hz",
        "theta_zero_count", "theta_direction", "alpha_down_count",
        "alpha_clockwise_sign", "software_theta_limit_deg",
        "commissioning_pwm_limit", "actor_file",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing hardware configuration keys: {sorted(missing)}")
    if config.get("deployment_policy_version") != "V20-RATIO160-EXPERIMENTAL":
        raise ValueError(
            "This controller requires "
            "deployment_policy_version='V20-RATIO160-EXPERIMENTAL'"
        )
    if bool(config.get("capture_action_slew_enabled", False)):
        raise ValueError(
            "V20 remains a single SAC policy; capture_action_slew_enabled must remain false"
        )
    warning_limit = float(config["theta_guard_warning_deg"])
    software_limit = float(config["software_theta_limit_deg"])
    firmware_limit = float(config["firmware_theta_limit_deg"])
    if not 0.0 < warning_limit < software_limit < firmware_limit < 180.0:
        raise ValueError(
            "Theta guard thresholds must satisfy 0 < warning < software < firmware < 180"
        )
    excitation = config.get("upright_excitation", {})
    if excitation:
        required_excitation = {
            "enabled", "amplitude_pwm", "pulse_steps", "rest_steps",
            "dwell_steps", "pattern", "start_alpha_deg", "start_theta_deg",
            "start_theta_dot_deg_s", "start_alpha_dot_deg_s",
            "abort_alpha_deg", "abort_theta_deg", "abort_theta_dot_deg_s",
            "abort_alpha_dot_deg_s",
        }
        missing_excitation = required_excitation - set(excitation)
        if missing_excitation:
            raise ValueError(
                "Missing upright excitation keys: "
                + ", ".join(sorted(missing_excitation))
            )
        if not 0 < int(excitation["amplitude_pwm"]) <= 20:
            raise ValueError("upright excitation amplitude_pwm must be in [1, 20]")
        if int(excitation["pulse_steps"]) <= 0 or int(excitation["rest_steps"]) <= 0:
            raise ValueError("upright excitation pulse/rest steps must be positive")
        if int(excitation["dwell_steps"]) <= 0:
            raise ValueError("upright excitation dwell_steps must be positive")
        pattern = list(excitation["pattern"])
        if not pattern or any(int(value) not in (-1, 1) for value in pattern):
            raise ValueError("upright excitation pattern must contain only -1 and +1")
        if not (
            0.0 < float(excitation["start_alpha_deg"])
            < float(excitation["abort_alpha_deg"])
            < 30.0
        ):
            raise ValueError("excitation alpha thresholds must satisfy 0 < start < abort < 30")
        if not (
            0.0 < float(excitation["start_theta_deg"])
            < float(excitation["abort_theta_deg"])
            < warning_limit
        ):
            raise ValueError(
                "excitation theta thresholds must satisfy 0 < start < abort < guard warning"
            )
    disturbance_settings = config.get("disturbance_test", {})
    if disturbance_settings:
        DisturbancePulse(
            config,
            enabled=True,
            pulse_pwm=int(disturbance_settings.get("default_pulse_pwm", 20)),
        )
    return config


def calibrated_angles(theta_raw: int, alpha_raw: int, config: dict) -> tuple[float, float]:
    count_to_rad = 2.0 * math.pi / float(config["encoder_counts_per_revolution"])
    theta = (
        float(config["theta_direction"])
        * wrap_count(theta_raw - int(config["theta_zero_count"]))
        * count_to_rad
    )
    alpha = wrap_pi(
        math.pi
        + float(config["alpha_clockwise_sign"])
        * wrap_count(alpha_raw - int(config["alpha_down_count"]))
        * count_to_rad
    )
    return theta, alpha


class VelocityEstimator:
    def __init__(self, cutoff_hz: float):
        self.cutoff_hz = float(cutoff_hz)
        self.previous_device_us: int | None = None
        self.previous_theta = 0.0
        self.previous_alpha = 0.0
        self.theta_dot = 0.0
        self.alpha_dot = 0.0

    def update(self, device_us: int, theta: float, alpha: float) -> tuple[float, float]:
        if self.previous_device_us is None:
            self.previous_device_us = int(device_us)
            self.previous_theta = float(theta)
            self.previous_alpha = float(alpha)
            return 0.0, 0.0

        elapsed_us = (int(device_us) - self.previous_device_us) & 0xFFFFFFFF
        dt = elapsed_us * 1e-6
        if dt < 0.004 or dt > 0.05:
            self.previous_device_us = int(device_us)
            self.previous_theta = float(theta)
            self.previous_alpha = float(alpha)
            self.theta_dot = 0.0
            self.alpha_dot = 0.0
            return self.theta_dot, self.alpha_dot

        raw_theta_dot = wrap_pi(theta - self.previous_theta) / dt
        raw_alpha_dot = wrap_pi(alpha - self.previous_alpha) / dt
        smoothing = 1.0 - math.exp(-2.0 * math.pi * self.cutoff_hz * dt)
        self.theta_dot += smoothing * (raw_theta_dot - self.theta_dot)
        self.alpha_dot += smoothing * (raw_alpha_dot - self.alpha_dot)
        self.previous_device_us = int(device_us)
        self.previous_theta = float(theta)
        self.previous_alpha = float(alpha)
        return self.theta_dot, self.alpha_dot


class CaptureActionSlewLimiter:
    """Rate-limit policy commands only while the pendulum is near upright."""

    def __init__(self, config: dict):
        self.enabled = bool(config.get("capture_action_slew_enabled", False))
        self.enter_rad = math.radians(float(config.get("capture_enter_deg", 10.0)))
        self.exit_rad = math.radians(float(config.get("capture_exit_deg", 30.0)))
        self.max_step = float(config.get("capture_action_max_step", 0.25))
        if not 0.0 < self.enter_rad < self.exit_rad < math.pi:
            raise ValueError("Capture thresholds must satisfy 0 < enter < exit < 180 degrees")
        if not 0.0 < self.max_step <= 2.0:
            raise ValueError("capture_action_max_step must be in (0, 2]")
        self.previous_action = 0.0
        self.capture_active = False

    def update(self, raw_action: float, alpha_rad: float) -> tuple[float, bool]:
        raw_action = float(np.clip(raw_action, -1.0, 1.0))
        if not self.enabled:
            self.previous_action = raw_action
            return raw_action, False

        abs_alpha = abs(wrap_pi(alpha_rad))
        if not self.capture_active and abs_alpha <= self.enter_rad:
            self.capture_active = True
        elif self.capture_active and abs_alpha >= self.exit_rad:
            self.capture_active = False

        if self.capture_active:
            command_action = float(np.clip(
                raw_action,
                self.previous_action - self.max_step,
                self.previous_action + self.max_step,
            ))
        else:
            command_action = raw_action
        self.previous_action = command_action
        return command_action, self.capture_active


class DisturbancePulse:
    """Repeated safety-gated PWM pulses applied during balanced operation."""

    def __init__(
        self,
        config: dict,
        enabled: bool = False,
        pulse_pwm: int | None = None,
    ):
        settings = dict(config.get("disturbance_test", {}))
        self.enabled = bool(enabled and settings.get("enabled", False))
        default_pwm = int(settings.get("default_pulse_pwm", 20))
        self.pulse_pwm = int(default_pwm if pulse_pwm is None else pulse_pwm)
        self.max_abs_pwm = int(settings.get("max_abs_pulse_pwm", 40))
        if self.enabled and not 0 < abs(self.pulse_pwm) <= self.max_abs_pwm:
            raise ValueError(
                f"disturbance pulse must be nonzero and within +/-{self.max_abs_pwm} PWM"
            )
        self.target_pulse_count = int(settings.get("pulse_count", 1))
        self.output_mode = str(settings.get("output_mode", "additive"))
        if self.enabled and not 1 <= self.target_pulse_count <= 20:
            raise ValueError("disturbance pulse_count must be between 1 and 20")
        if self.output_mode not in ("additive", "fixed_override"):
            raise ValueError("disturbance output_mode must be additive or fixed_override")
        control_hz = float(config["control_hz"])
        self.pulse_duration_s = float(settings.get("pulse_duration_s", 0.10))
        self.required_dwell_s = float(settings.get("required_balanced_dwell_s", 0.50))
        self.recovery_dwell_s = float(settings.get("recovery_dwell_s", 0.50))
        self.minimum_elapsed_s = float(settings.get("minimum_elapsed_s", 2.0))
        self.pulse_steps = max(1, int(round(self.pulse_duration_s * control_hz)))
        self.required_dwell_steps = max(1, int(round(self.required_dwell_s * control_hz)))
        self.recovery_dwell_steps = max(1, int(round(self.recovery_dwell_s * control_hz)))
        self.start_alpha = math.radians(float(settings.get("start_alpha_deg", 10.0)))
        self.start_alpha_dot = math.radians(
            float(settings.get("start_alpha_dot_deg_s", 20.0))
        )
        self.start_theta = math.radians(float(settings.get("start_theta_deg", 120.0)))
        self.start_theta_dot = math.radians(
            float(settings.get("start_theta_dot_deg_s", 180.0))
        )
        self.abort_alpha = math.radians(float(settings.get("abort_alpha_deg", 20.0)))
        self.abort_theta = math.radians(float(settings.get("abort_theta_deg", 130.0)))
        if self.enabled and not (
            self.pulse_duration_s > 0.0
            and self.required_dwell_s > 0.0
            and self.recovery_dwell_s > 0.0
            and self.minimum_elapsed_s >= 0.0
        ):
            raise ValueError("disturbance timing values must be positive")
        if self.enabled and not 0.0 < self.start_alpha < self.abort_alpha < math.pi:
            raise ValueError("disturbance alpha thresholds must satisfy 0 < start < abort")
        if self.enabled and not 0.0 < self.start_theta < self.abort_theta:
            raise ValueError("disturbance theta thresholds must satisfy 0 < start < abort")
        self.phase = "disabled" if not self.enabled else "waiting"
        self.dwell_count = 0
        self.pulse_step = 0
        self.recovery_count = 0
        self.started = False
        self.complete = False
        self.aborted = False
        self.abort_reason = ""
        self.recovered = False
        self.balance_lost_after_pulse = False
        self.active_samples = 0
        self.pulses_started = 0
        self.completed_pulses = 0
        self.trigger_elapsed_s: float | None = None
        self.pulse_end_elapsed_s: float | None = None
        self.recovery_time_s: float | None = None
        self.pre_theta_deg: float | None = None
        self.pre_alpha_deg: float | None = None

    def _balanced(self, alpha: float, alpha_dot: float) -> bool:
        return abs(alpha) <= self.start_alpha and abs(alpha_dot) <= self.start_alpha_dot

    def _start_gate(
        self, elapsed_s: float, theta: float, alpha: float,
        theta_dot: float, alpha_dot: float,
    ) -> bool:
        return (
            elapsed_s >= self.minimum_elapsed_s
            and self._balanced(alpha, alpha_dot)
            and abs(theta) <= self.start_theta
            and abs(theta_dot) <= self.start_theta_dot
        )

    def update(
        self, elapsed_s: float, theta: float, alpha: float,
        theta_dot: float, alpha_dot: float,
    ) -> dict:
        gate_ready = self._start_gate(elapsed_s, theta, alpha, theta_dot, alpha_dot)
        balanced = self._balanced(alpha, alpha_dot)
        if not self.enabled or self.complete or self.aborted:
            return self._result(0, gate_ready, balanced)

        if self.phase == "waiting":
            self.dwell_count = self.dwell_count + 1 if gate_ready else 0
            if self.dwell_count < self.required_dwell_steps:
                return self._result(0, gate_ready, balanced)
            self.started = True
            self.phase = "pulse"
            self.pulses_started += 1
            if self.trigger_elapsed_s is None:
                self.trigger_elapsed_s = float(elapsed_s)
            self.pre_theta_deg = math.degrees(theta)
            self.pre_alpha_deg = math.degrees(alpha)

        if self.phase == "pulse":
            if abs(theta) >= self.abort_theta:
                self.aborted = True
                self.abort_reason = "theta_abort"
                self.phase = "aborted"
                return self._result(0, gate_ready, balanced)
            if abs(alpha) >= self.abort_alpha:
                self.aborted = True
                self.abort_reason = "alpha_abort"
                self.phase = "aborted"
                return self._result(0, gate_ready, balanced)
            self.active_samples += 1
            self.pulse_step += 1
            command = self.pulse_pwm
            if self.pulse_step >= self.pulse_steps:
                self.phase = "recovery"
                self.pulse_end_elapsed_s = float(elapsed_s)
            return self._result(command, gate_ready, balanced)

        if self.phase == "recovery":
            if balanced:
                self.recovery_count += 1
            else:
                self.balance_lost_after_pulse = True
                self.recovery_count = 0
            if self.recovery_count >= self.recovery_dwell_steps:
                pulse_end = self.pulse_end_elapsed_s or elapsed_s
                self.recovery_time_s = max(0.0, float(elapsed_s) - pulse_end)
                self.completed_pulses += 1
                if self.completed_pulses >= self.target_pulse_count:
                    self.recovered = True
                    self.complete = True
                    self.phase = "complete"
                else:
                    self.phase = "waiting"
                    self.dwell_count = 0
                    self.pulse_step = 0
                    self.recovery_count = 0
            return self._result(0, gate_ready, balanced)

        return self._result(0, gate_ready, balanced)

    def _result(self, command: int, gate_ready: bool, balanced: bool) -> dict:
        return {
            "disturbance_pwm_commanded": int(command),
            "disturbance_active": bool(command),
            "disturbance_gate_ready": bool(gate_ready),
            "disturbance_balanced": bool(balanced),
            "disturbance_phase": self.phase,
            "disturbance_started": bool(self.started),
            "disturbance_complete": bool(self.complete),
            "disturbance_aborted": bool(self.aborted),
            "disturbance_abort_reason": self.abort_reason,
            "disturbance_recovered": bool(self.recovered),
            "disturbance_balance_lost": bool(self.balance_lost_after_pulse),
            "disturbance_trigger_elapsed_s": self.trigger_elapsed_s,
            "disturbance_recovery_time_s": self.recovery_time_s,
            "disturbance_target_pulses": self.target_pulse_count,
            "disturbance_pulses_started": self.pulses_started,
            "disturbance_completed_pulses": self.completed_pulses,
        }

    def summary(self) -> dict:
        return {
            "enabled": self.enabled,
            "pulse_pwm": self.pulse_pwm,
            "output_mode": self.output_mode,
            "target_pulse_count": self.target_pulse_count,
            "pulse_duration_s": self.pulse_duration_s,
            "required_balanced_dwell_s": self.required_dwell_s,
            "recovery_dwell_s": self.recovery_dwell_s,
            "started": self.started,
            "complete": self.complete,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "active_samples": self.active_samples,
            "pulses_started": self.pulses_started,
            "completed_pulses": self.completed_pulses,
            "recovered": self.recovered,
            "balance_lost_after_pulse": self.balance_lost_after_pulse,
            "trigger_elapsed_s": self.trigger_elapsed_s,
            "pulse_end_elapsed_s": self.pulse_end_elapsed_s,
            "recovery_time_s": self.recovery_time_s,
            "pre_theta_deg": self.pre_theta_deg,
            "pre_alpha_deg": self.pre_alpha_deg,
        }


class UprightExcitation:
    """Deterministic, one-shot PWM excitation gated by a quiet upright state."""

    def __init__(self, config: dict, enabled: bool = False):
        settings = dict(config.get("upright_excitation", {}))
        self.enabled = bool(enabled and settings.get("enabled", False))
        self.amplitude_pwm = int(settings.get("amplitude_pwm", 0))
        self.pulse_steps = int(settings.get("pulse_steps", 1))
        self.rest_steps = int(settings.get("rest_steps", 1))
        self.dwell_steps = int(settings.get("dwell_steps", 1))
        self.pattern = tuple(int(value) for value in settings.get("pattern", (1, -1)))
        self.start_alpha = math.radians(float(settings.get("start_alpha_deg", 6.0)))
        self.start_theta = math.radians(float(settings.get("start_theta_deg", 30.0)))
        self.start_theta_dot = math.radians(
            float(settings.get("start_theta_dot_deg_s", 40.0))
        )
        self.start_alpha_dot = math.radians(
            float(settings.get("start_alpha_dot_deg_s", 25.0))
        )
        self.abort_alpha = math.radians(float(settings.get("abort_alpha_deg", 12.0)))
        self.abort_theta = math.radians(float(settings.get("abort_theta_deg", 45.0)))
        self.abort_theta_dot = math.radians(
            float(settings.get("abort_theta_dot_deg_s", 120.0))
        )
        self.abort_alpha_dot = math.radians(
            float(settings.get("abort_alpha_dot_deg_s", 120.0))
        )
        self.dwell_count = 0
        self.started = False
        self.complete = False
        self.aborted = False
        self.abort_reason = ""
        self.phase = "disabled" if not self.enabled else "waiting"
        self.phase_step = 0
        self.pulse_index = 0
        self.active_samples = 0

    def _start_gate(self, theta, alpha, theta_dot, alpha_dot):
        return (
            abs(alpha) <= self.start_alpha
            and abs(theta) <= self.start_theta
            and abs(theta_dot) <= self.start_theta_dot
            and abs(alpha_dot) <= self.start_alpha_dot
        )

    def _unsafe_reason(self, theta, alpha, theta_dot, alpha_dot):
        checks = (
            (abs(alpha) > self.abort_alpha, "alpha_abort"),
            (abs(theta) > self.abort_theta, "theta_abort"),
            (abs(theta_dot) > self.abort_theta_dot, "theta_dot_abort"),
            (abs(alpha_dot) > self.abort_alpha_dot, "alpha_dot_abort"),
        )
        return next((reason for unsafe, reason in checks if unsafe), "")

    def update(self, theta, alpha, theta_dot, alpha_dot):
        gate_ready = self._start_gate(theta, alpha, theta_dot, alpha_dot)
        if not self.enabled or self.complete or self.aborted:
            return self._result(0, gate_ready)

        if self.started:
            reason = self._unsafe_reason(theta, alpha, theta_dot, alpha_dot)
            if reason:
                self.aborted = True
                self.abort_reason = reason
                self.phase = "aborted"
                return self._result(0, gate_ready)
        else:
            self.dwell_count = self.dwell_count + 1 if gate_ready else 0
            if self.dwell_count < self.dwell_steps:
                self.phase = "waiting"
                return self._result(0, gate_ready)
            self.started = True
            self.phase = "pulse"
            self.phase_step = 0
            self.pulse_index = 0

        if self.phase == "pulse":
            excitation_pwm = self.pattern[self.pulse_index] * self.amplitude_pwm
            self.active_samples += 1
            self.phase_step += 1
            if self.phase_step >= self.pulse_steps:
                self.phase = "rest"
                self.phase_step = 0
            return self._result(excitation_pwm, gate_ready)

        self.phase_step += 1
        if self.phase_step >= self.rest_steps:
            self.phase_step = 0
            self.pulse_index += 1
            if self.pulse_index >= len(self.pattern):
                self.complete = True
                self.phase = "complete"
            else:
                self.phase = "pulse"
        return self._result(0, gate_ready)

    def _result(self, excitation_pwm, gate_ready):
        return {
            "excitation_pwm_commanded": int(excitation_pwm),
            "excitation_gate_ready": bool(gate_ready),
            "excitation_started": bool(self.started),
            "excitation_complete": bool(self.complete),
            "excitation_aborted": bool(self.aborted),
            "excitation_abort_reason": self.abort_reason,
            "excitation_phase": self.phase,
            "excitation_pulse_index": int(self.pulse_index),
            "excitation_phase_step": int(self.phase_step),
        }

    def summary(self):
        return {
            "enabled": self.enabled,
            "started": self.started,
            "complete": self.complete,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "active_samples": self.active_samples,
            "completed_pulses": min(
                self.pulse_index + int(self.complete), len(self.pattern)
            ) if self.started else 0,
        }


class NumpyActor:
    """Deterministic two-layer actor; no PyTorch installation is required."""

    def __init__(self, actor_path: Path):
        archive = np.load(actor_path)
        self.weights = {name: archive[name] for name in archive.files}

    def select_action(self, observation: np.ndarray) -> float:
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
        action = np.tanh(mean) * weights["action_scale"] + weights["action_bias"]
        return float(action[0])


def load_actor(actor_path: Path) -> tuple[NumpyActor, dict, int]:
    metadata = json.loads(actor_path.with_suffix(".json").read_text(encoding="utf-8"))
    training_config = {
        "environment": {
            "theta_limit_deg": metadata["theta_limit_deg"],
            "theta_velocity_scale_deg_s": metadata["theta_velocity_scale_deg_s"],
            "alpha_velocity_scale_deg_s": metadata["alpha_velocity_scale_deg_s"],
            "command_queue_observation_steps": metadata.get(
                "command_queue_observation_steps", 0
            ),
        }
    }
    return NumpyActor(actor_path), training_config, int(metadata["checkpoint_step"])


def policy_observation(
    theta: float,
    alpha: float,
    theta_dot: float,
    alpha_dot: float,
    training_config: dict,
    pending_command: float = 0.0,
) -> np.ndarray:
    environment = training_config["environment"]
    theta_limit = math.radians(float(environment["theta_limit_deg"]))
    theta_velocity_scale = math.radians(
        float(environment.get("theta_velocity_scale_deg_s", 400.0))
    )
    alpha_velocity_scale = math.radians(
        float(environment.get("alpha_velocity_scale_deg_s", 800.0))
    )
    queue_steps = int(environment.get("command_queue_observation_steps", 0))
    if queue_steps not in (0, 1):
        raise ValueError(
            "This controller supports zero or one pending-command observation"
        )
    observation = [
        theta / theta_limit,
        math.sin(alpha),
        math.cos(alpha),
        theta_dot / theta_velocity_scale,
        alpha_dot / alpha_velocity_scale,
    ]
    if queue_steps == 1:
        observation.append(float(np.clip(pending_command, -1.0, 1.0)))
    return np.asarray(observation, dtype=np.float32)


def parse_data(line: str) -> dict | None:
    fields = line.strip().split(",")
    if len(fields) != 8 or fields[0] != "DATA":
        return None
    return {
        "device_us": int(fields[1]),
        "theta_raw": int(fields[2]),
        "alpha_raw": int(fields[3]),
        "applied_pwm": int(fields[4]),
        "armed": bool(int(fields[5])),
        "fault": int(fields[6]),
        "sequence": int(fields[7]),
    }


class FirmwareLink:
    def __init__(
        self,
        port: str,
        baud_rate: int,
        expected_firmware_id: str,
        open_delay_s: float = 2.0,
    ):
        try:
            import serial
        except ImportError as error:
            raise RuntimeError("pyserial is required: pip install pyserial") from error
        self.serial = serial.Serial(
            port=port,
            baudrate=int(baud_rate),
            timeout=0.03,
            write_timeout=0.03,
        )
        # Opening the Nano USB serial port normally toggles DTR and resets the board.
        # Wait for its bootloader and setup() before requesting the firmware identity.
        time.sleep(float(open_delay_s))
        self.serial.reset_input_buffer()
        self.send("INFO")
        deadline = time.perf_counter() + 1.0
        response = ""
        while time.perf_counter() < deadline:
            response = self.readline()
            if response.startswith("READY,"):
                break
        if not response.startswith(f"READY,{expected_firmware_id},"):
            self.close()
            raise RuntimeError(
                f"Unexpected firmware response: {response!r}. Upload {expected_firmware_id}."
            )

    def send(self, command: str) -> None:
        self.serial.write((command + "\n").encode("ascii"))
        self.serial.flush()

    def readline(self) -> str:
        return self.serial.readline().decode("ascii", errors="replace").strip()

    def close(self) -> None:
        if self.serial.is_open:
            try:
                self.send("STOP")
            except Exception:
                pass
            self.serial.close()


def enriched_sample(raw: dict, estimator: VelocityEstimator, config: dict) -> dict:
    theta, alpha = calibrated_angles(raw["theta_raw"], raw["alpha_raw"], config)
    theta_dot, alpha_dot = estimator.update(raw["device_us"], theta, alpha)
    return {
        **raw,
        "theta_rad": theta,
        "alpha_rad": alpha,
        "theta_dot_rad_s": theta_dot,
        "alpha_dot_rad_s": alpha_dot,
        "theta_deg": math.degrees(theta),
        "alpha_deg": math.degrees(alpha),
        "theta_dot_deg_s": math.degrees(theta_dot),
        "alpha_dot_deg_s": math.degrees(alpha_dot),
    }


def collect_samples(link: FirmwareLink, config: dict, duration_s: float) -> list[dict]:
    estimator = VelocityEstimator(float(config["velocity_filter_cutoff_hz"]))
    samples: list[dict] = []
    link.send("STREAM")
    deadline = time.perf_counter() + float(duration_s)
    while time.perf_counter() < deadline:
        raw = parse_data(link.readline())
        if raw is not None:
            samples.append(enriched_sample(raw, estimator, config))
    if not samples:
        raise RuntimeError("No telemetry received from the Arduino Nano.")
    return samples


def print_sample(sample: dict) -> None:
    print(
        f"theta={sample['theta_deg']:8.3f} deg  "
        f"alpha={sample['alpha_deg']:8.3f} deg  "
        f"theta_dot={sample['theta_dot_deg_s']:8.2f} deg/s  "
        f"alpha_dot={sample['alpha_dot_deg_s']:8.2f} deg/s  "
        f"PWM={sample['applied_pwm']:4d}  "
        f"fault={FAULT_NAMES.get(sample['fault'], sample['fault'])}"
    )


def wait_for_message(link: FirmwareLink, prefix: str, timeout_s: float = 1.0) -> str:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        line = link.readline()
        if line.startswith(prefix):
            return line
    raise RuntimeError(f"Timed out waiting for firmware response {prefix!r}.")


def stop_and_verify(link: FirmwareLink, timeout_s: float = 1.0) -> dict:
    """Command STOP and verify both its acknowledgement and a safe telemetry state."""
    link.send("STOP")
    saw_ack = False
    safe_state = None
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        line = link.readline()
        if line.startswith("STOP,USER"):
            saw_ack = True
            if safe_state is not None:
                return safe_state
            continue
        raw = parse_data(line)
        if raw is not None and not raw["armed"] and raw["applied_pwm"] == 0:
            safe_state = raw
            if saw_ack:
                return safe_state
    missing = []
    if not saw_ack:
        missing.append("STOP acknowledgement")
    if safe_state is None:
        missing.append("disarmed PWM=0 telemetry")
    raise RuntimeError("STOP verification failed: missing " + " and ".join(missing) + ".")


def enter_stop_requested() -> bool:
    """Return true once a complete line is available on the Pi terminal."""
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    except (OSError, ValueError):
        return False
    if not readable:
        return False
    sys.stdin.readline()
    return True


def verify_preflight(samples: list[dict], config: dict) -> None:
    theta_values = np.asarray([row["theta_deg"] for row in samples], dtype=float)
    alpha_values = np.unwrap(np.asarray([row["alpha_rad"] for row in samples], dtype=float))
    last = samples[-1]
    alpha_down_error = abs(abs(last["alpha_deg"]) - 180.0)
    failures = []
    if abs(last["theta_deg"]) > float(config["preflight_theta_deg"]):
        failures.append("theta is not at zero")
    if alpha_down_error > float(config["preflight_alpha_down_error_deg"]):
        failures.append("pendulum is not downward")
    if np.ptp(theta_values) > float(config["preflight_theta_motion_deg"]):
        failures.append("theta is moving")
    if math.degrees(float(np.ptp(alpha_values))) > float(config["preflight_alpha_motion_deg"]):
        failures.append("alpha is moving")
    if last["fault"] != 0:
        failures.append(f"firmware fault {FAULT_NAMES.get(last['fault'], last['fault'])}")
    if failures:
        raise RuntimeError("Preflight failed: " + "; ".join(failures))


def write_log(
    rows: list[dict],
    config: dict,
    checkpoint_path: Path,
    checkpoint_step: int,
    run_metadata: dict | None = None,
) -> Path:
    log_dir = HERE / "hardware_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = log_dir / f"commissioning_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "created_local_time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "configuration": config,
        "samples": len(rows),
        **(run_metadata or {}),
    }
    csv_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return csv_path


def write_monitor_log(rows: list[dict], duration_s: float) -> Path:
    log_dir = HERE / "hardware_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = log_dir / f"monitor_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "created_local_time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "mode": "monitor",
        "motor_enabled": False,
        "requested_duration_s": float(duration_s),
        "samples": len(rows),
    }
    csv_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return csv_path


def write_direction_log(rows: list[dict], metadata: dict) -> Path:
    log_dir = HERE / "hardware_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = log_dir / f"direction_test_{stamp}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = {
        "created_local_time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "mode": "direction-test",
        **metadata,
        "samples": len(rows),
    }
    csv_path.with_suffix(".json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return csv_path


def run_monitor(config: dict, port: str, duration_s: float) -> None:
    link = FirmwareLink(
        port,
        config["baud_rate"],
        config["firmware_id"],
        config.get("serial_open_delay_s", 2.0),
    )
    try:
        samples = collect_samples(link, config, duration_s)
        print_sample(samples[-1])
        print(f"Received {len(samples)} samples in {duration_s:.1f} s (motor disabled).")
        path = write_monitor_log(samples, duration_s)
        print(f"Monitor log saved: {path}")
    finally:
        link.close()


def run_safety_test(config: dict, port: str) -> None:
    firmware_theta_limit_deg = float(config.get("firmware_theta_limit_deg", 25.0))
    print("MOTOR PSU MUST REMAIN DISCONNECTED FOR THIS TEST.")
    input("Set theta to zero and let alpha hang downward, then press Enter: ")
    link = FirmwareLink(
        port,
        config["baud_rate"],
        config["firmware_id"],
        config.get("serial_open_delay_s", 2.0),
    )
    try:
        preflight = collect_samples(link, config, float(config["preflight_duration_s"]))
        print_sample(preflight[-1])
        verify_preflight(preflight, config)
        print("Preflight: PASS")

        link.send("RESET")
        wait_for_message(link, "RESET,OK")
        link.send("ARM")
        wait_for_message(link, "ARMED")
        link.send("PWM,9001,20")

        saw_command = False
        saw_watchdog_message = False
        saw_safe_watchdog_state = False
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            line = link.readline()
            if line == "FAULT,WATCHDOG":
                saw_watchdog_message = True
                continue
            raw = parse_data(line)
            if raw is None:
                continue
            if raw["armed"] and raw["applied_pwm"] == 20:
                saw_command = True
            if raw["fault"] == 1 and not raw["armed"] and raw["applied_pwm"] == 0:
                saw_safe_watchdog_state = True
                break
        if not saw_command:
            raise RuntimeError("Watchdog test did not observe the test command.")
        if not saw_watchdog_message or not saw_safe_watchdog_state:
            raise RuntimeError("Watchdog did not disarm the firmware and return PWM to zero.")
        print("60 ms command watchdog: PASS (disarmed, PWM returned to zero)")

        input(
            "Return theta to zero with alpha downward. Press Enter, then slowly move "
            f"theta by hand beyond +{firmware_theta_limit_deg:g} or "
            f"-{firmware_theta_limit_deg:g} degrees: "
        )
        link.send("RESET")
        wait_for_message(link, "RESET,OK")
        link.send("ARM")
        wait_for_message(link, "ARMED")

        sequence = 9100
        triggered = False
        safe_state = False
        last_command_time = 0.0
        deadline = time.perf_counter() + 15.0
        while time.perf_counter() < deadline:
            now = time.perf_counter()
            if not triggered and now - last_command_time >= 0.02:
                link.send(f"PWM,{sequence},0")
                sequence += 1
                last_command_time = now
            line = link.readline()
            if line == "FAULT,THETA_LIMIT":
                triggered = True
                continue
            raw = parse_data(line)
            if raw is None:
                continue
            if raw["fault"] == 1:
                raise RuntimeError("Watchdog fired during theta-cutoff keepalive.")
            if raw["fault"] == 2:
                triggered = True
                safe_state = not raw["armed"] and raw["applied_pwm"] == 0
                if safe_state:
                    break
        if not triggered or not safe_state:
            raise RuntimeError("Theta cutoff was not observed within 15 seconds.")
        print(
            f"+/-{firmware_theta_limit_deg:g} degree theta cutoff: PASS "
            "(disarmed, PWM returned to zero)"
        )
        print("Motor-off safety test: PASS")
    finally:
        link.close()


def run_direction_test(config: dict, port: str, pulse_pwm: int) -> None:
    if pulse_pwm not in (-60, 60):
        raise ValueError("Direction-test PWM must be either -60 or +60.")
    pulse_start_s = 0.25
    pulse_duration_s = 0.20
    test_duration_s = 1.25
    host_theta_abort_deg = 8.0
    signed_pwm = f"{pulse_pwm:+d}"
    required_phrase = f"RUN {signed_pwm} DIRECTION TEST"
    print(f"This test applies {signed_pwm} PWM for 0.20 seconds. The SAC policy is not used.")
    confirmation = input(
        f"Type {required_phrase} only after the apparatus and PSU are ready: "
    )
    if confirmation != required_phrase:
        raise RuntimeError("Direction test cancelled; the required phrase did not match.")

    link = FirmwareLink(
        port,
        config["baud_rate"],
        config["firmware_id"],
        config.get("serial_open_delay_s", 2.0),
    )
    rows: list[dict] = []
    estimator = VelocityEstimator(float(config["velocity_filter_cutoff_hz"]))
    stop_sent = False
    try:
        preflight = collect_samples(link, config, float(config["preflight_duration_s"]))
        print_sample(preflight[-1])
        verify_preflight(preflight, config)
        print("Powered-test preflight: PASS")

        link.send("RESET")
        wait_for_message(link, "RESET,OK")
        link.send("ARM")
        wait_for_message(link, "ARMED")

        start = time.perf_counter()
        next_command = start
        sequence = 12000
        while time.perf_counter() - start < test_duration_s:
            now = time.perf_counter()
            elapsed = now - start
            command_pwm = pulse_pwm if pulse_start_s <= elapsed < pulse_start_s + pulse_duration_s else 0
            if now >= next_command:
                link.send(f"PWM,{sequence},{command_pwm}")
                sequence += 1
                next_command = now + 0.02

            raw = parse_data(link.readline())
            if raw is None:
                continue
            sample = enriched_sample(raw, estimator, config)
            sample["host_elapsed_s"] = elapsed
            rows.append(sample)
            if sample["fault"] != 0:
                raise RuntimeError(
                    f"Firmware fault during direction test: "
                    f"{FAULT_NAMES.get(sample['fault'], sample['fault'])}"
                )
            if abs(sample["theta_deg"]) >= host_theta_abort_deg:
                link.send("STOP")
                stop_sent = True
                raise RuntimeError(
                    f"Host direction-test cutoff reached at theta={sample['theta_deg']:.3f} degrees."
                )

        link.send("STOP")
        stop_sent = True
        wait_for_message(link, "STOP,USER")
        if not rows:
            raise RuntimeError("No telemetry recorded during direction test.")
        powered = [row for row in rows if row["applied_pwm"] == pulse_pwm]
        if not powered:
            raise RuntimeError(f"The {signed_pwm} PWM pulse was not observed in telemetry.")
        baseline_rows = [row for row in rows if row["host_elapsed_s"] < pulse_start_s]
        if not baseline_rows:
            raise RuntimeError("Direction test has no pre-pulse baseline.")
        baseline_theta = sum(row["theta_deg"] for row in baseline_rows) / len(baseline_rows)
        response_rows = [
            row for row in rows
            if pulse_start_s <= row["host_elapsed_s"] <= pulse_start_s + pulse_duration_s + 0.30
        ]
        peak_row = max(response_rows, key=lambda row: abs(row["theta_deg"] - baseline_theta))
        theta_change = peak_row["theta_deg"] - baseline_theta
        metadata = {
            "pulse_pwm": pulse_pwm,
            "pulse_start_s": pulse_start_s,
            "pulse_duration_s": pulse_duration_s,
            "host_theta_abort_deg": host_theta_abort_deg,
            "baseline_theta_deg": baseline_theta,
            "peak_theta_change_deg": theta_change,
            "expected_theta_sign": "positive" if pulse_pwm > 0 else "negative",
        }
        path = write_direction_log(rows, metadata)
        print(f"Peak theta change from baseline: {theta_change:+.3f} degrees")
        print(f"Direction-test log saved: {path}")
        if abs(theta_change) < 0.5:
            raise RuntimeError("Movement was too small to determine motor direction.")
        if pulse_pwm * theta_change < 0.0:
            raise RuntimeError(
                f"Motor direction mismatch: {signed_pwm} PWM produced "
                f"{'positive' if theta_change > 0 else 'negative'} theta."
            )
        print(
            f"{signed_pwm} PWM -> "
            f"{'positive' if pulse_pwm > 0 else 'negative'} theta direction: PASS"
        )
    finally:
        if not stop_sent:
            try:
                link.send("STOP")
            except Exception:
                pass
        link.close()


def run_policy(
    config: dict,
    port: str,
    checkpoint_path: Path,
    duration_s: float,
    upright_excitation: bool = False,
    disturbance_pwm: int | None = None,
    enter_to_arm: bool = False,
) -> None:
    agent, training_config, checkpoint_step = load_actor(checkpoint_path)
    pwm_limit = int(config["commissioning_pwm_limit"])
    theta_limit = math.radians(float(config["software_theta_limit_deg"]))
    theta_guard_warning = math.radians(float(config["theta_guard_warning_deg"]))
    policy_alpha_sign = float(config.get("policy_alpha_sign", 1.0))
    if policy_alpha_sign not in (-1.0, 1.0):
        raise ValueError("policy_alpha_sign must be either -1.0 or +1.0")
    link = FirmwareLink(
        port,
        config["baud_rate"],
        config["firmware_id"],
        config.get("serial_open_delay_s", 2.0),
    )
    rows: list[dict] = []
    estimator = VelocityEstimator(float(config["velocity_filter_cutoff_hz"]))
    action_limiter = CaptureActionSlewLimiter(config)
    excitation = UprightExcitation(config, enabled=upright_excitation)
    disturbance = DisturbancePulse(
        config,
        enabled=disturbance_pwm is not None,
        pulse_pwm=disturbance_pwm,
    )
    termination_reason = "not_started"
    stop_sent = False
    stop_state = None
    theta_guard_was_active = False
    excitation_start_announced = False
    excitation_abort_announced = False
    excitation_complete_announced = False
    disturbance_announced_pulse_count = 0
    disturbance_abort_announced = False
    disturbance_recovery_announced = False
    if enter_to_arm and disturbance.enabled:
        confirmation = input(
            "Realign theta near 0 deg, let alpha hang downward, then press Enter: "
        ).strip()
        if confirmation:
            print("Not armed: the ready prompt accepts Enter only.")
            link.close()
            return
    try:
        preflight = collect_samples(link, config, float(config["preflight_duration_s"]))
        print_sample(preflight[-1])
        verify_preflight(preflight, config)
        print(
            f"Preflight passed. This commissioning run is capped at +/-{pwm_limit} PWM, "
            f"+/-{config['software_theta_limit_deg']} deg, and {duration_s:.1f} s."
        )
        print(
            f"Theta guard warning starts at +/-{config['theta_guard_warning_deg']} deg; "
            f"Nano hard cutoff is +/-{config['firmware_theta_limit_deg']} deg."
        )
        confirmation_phrase = "RUN V20 COMMISSIONING"
        if upright_excitation:
            confirmation_phrase = "RUN V20 UPRIGHT EXCITATION"
        elif disturbance.enabled:
            confirmation_phrase = "RUN V20 DISTURBANCE"
        if upright_excitation:
            settings = config["upright_excitation"]
            print(
                "Upright excitation is capture-gated: "
                f"+/-{settings['amplitude_pwm']} PWM, "
                f"{settings['pulse_steps']} control steps per pulse."
            )
            print(
                "It aborts for |alpha| > "
                f"{settings['abort_alpha_deg']} deg or |theta| > "
                f"{settings['abort_theta_deg']} deg."
            )
        elif disturbance.enabled:
            print(
                "DISTURBANCE TEST: "
                f"{disturbance.target_pulse_count} fixed-output pulses of "
                f"{disturbance.pulse_pwm:+d} PWM for "
                f"{disturbance.pulse_duration_s:.2f} s each after "
                f"{disturbance.required_dwell_s:.2f} s of continuous balance."
            )
            print(
                "The original V20 actor remains deterministic and unchanged; "
                "the SAC policy resumes between safety-gated pulses."
            )
        if not (enter_to_arm and disturbance.enabled):
            confirmation = input(
                f"Type {confirmation_phrase} to arm the motor: "
            ).strip()
            if confirmation != confirmation_phrase:
                print("Not armed.")
                return

        link.send("STOP")
        wait_for_message(link, "STOP,USER")
        link.send("RESET")
        wait_for_message(link, "RESET,OK")
        link.send("ARM")
        wait_for_message(link, "ARMED")
        sequence = 0
        link.send("PWM,0,0")
        pending_command = 0.0
        started = time.perf_counter()
        last_data_time = started
        termination_reason = "duration_complete"
        print("EMERGENCY STOP READY: click this terminal and press Enter at any time.")

        while time.perf_counter() - started < duration_s:
            if enter_stop_requested():
                stop_state = stop_and_verify(link)
                stop_sent = True
                termination_reason = "user_enter_stop"
                print("ENTER emergency stop: STOP acknowledged; Nano disarmed at PWM 0.")
                break
            line = link.readline()
            now = time.perf_counter()
            if enter_stop_requested():
                stop_state = stop_and_verify(link)
                stop_sent = True
                termination_reason = "user_enter_stop"
                print("ENTER emergency stop: STOP acknowledged; Nano disarmed at PWM 0.")
                break
            raw = parse_data(line)
            if raw is None:
                if now - last_data_time > float(config["serial_stale_timeout_s"]):
                    raise RuntimeError("Telemetry became stale; STOP sent.")
                continue
            last_data_time = now
            sample = enriched_sample(raw, estimator, config)
            if sample["fault"] != 0:
                raise RuntimeError(
                    f"Firmware fault: {FAULT_NAMES.get(sample['fault'], sample['fault'])}"
                )
            if not sample["armed"]:
                raise RuntimeError("Firmware did not arm or disarmed unexpectedly.")
            if abs(sample["theta_rad"]) >= theta_limit:
                stop_state = stop_and_verify(link)
                stop_sent = True
                termination_reason = "software_theta_limit"
                print("Software theta limit reached: STOP acknowledged; Nano disarmed at PWM 0.")
                break

            theta_guard_active = abs(sample["theta_rad"]) >= theta_guard_warning
            if theta_guard_active and not theta_guard_was_active:
                print(
                    "THETA GUARD WARNING: "
                    f"theta={sample['theta_deg']:+.1f} deg; policy remains active."
                )
            theta_guard_was_active = theta_guard_active

            policy_alpha_rad = policy_alpha_sign * sample["alpha_rad"]
            policy_alpha_dot_rad_s = policy_alpha_sign * sample["alpha_dot_rad_s"]
            observed_pending_command = pending_command
            observation = policy_observation(
                sample["theta_rad"], policy_alpha_rad,
                sample["theta_dot_rad_s"], policy_alpha_dot_rad_s,
                training_config, observed_pending_command,
            )
            action = agent.select_action(observation)
            base_command_action, capture_slew_active = action_limiter.update(
                action, policy_alpha_rad
            )
            base_requested_pwm = int(round(np.clip(
                base_command_action * 255.0, -pwm_limit, pwm_limit
            )))
            excitation_state = excitation.update(
                sample["theta_rad"],
                policy_alpha_rad,
                sample["theta_dot_rad_s"],
                policy_alpha_dot_rad_s,
            )
            if excitation_state["excitation_started"] and not excitation_start_announced:
                print("UPRIGHT EXCITATION STARTED: deterministic pulse sequence active.")
                excitation_start_announced = True
            if excitation_state["excitation_aborted"] and not excitation_abort_announced:
                print(
                    "UPRIGHT EXCITATION ABORTED: "
                    f"{excitation_state['excitation_abort_reason']}; "
                    "normal SAC policy remains active."
                )
                excitation_abort_announced = True
            if excitation_state["excitation_complete"] and not excitation_complete_announced:
                print("UPRIGHT EXCITATION COMPLETE: normal SAC policy continues.")
                excitation_complete_announced = True
            elapsed_s = now - started
            disturbance_state = disturbance.update(
                elapsed_s,
                sample["theta_rad"],
                policy_alpha_rad,
                sample["theta_dot_rad_s"],
                policy_alpha_dot_rad_s,
            )
            if (
                disturbance_state["disturbance_pulses_started"]
                > disturbance_announced_pulse_count
            ):
                pulse_number = disturbance_state["disturbance_pulses_started"]
                print(
                    f"DISTURBANCE PULSE {pulse_number}/"
                    f"{disturbance.target_pulse_count} STARTED: "
                    f"{disturbance.pulse_pwm:+d} PWM fixed output."
                )
                disturbance_announced_pulse_count = pulse_number
            if disturbance_state["disturbance_aborted"] and not disturbance_abort_announced:
                print(
                    "DISTURBANCE PULSE ABORTED: "
                    f"{disturbance_state['disturbance_abort_reason']}; "
                    "the original SAC policy continues."
                )
                disturbance_abort_announced = True
            if disturbance_state["disturbance_recovered"] and not disturbance_recovery_announced:
                print(
                    "DISTURBANCE RECOVERY CONFIRMED: continuous balance restored for "
                    f"{disturbance.recovery_dwell_s:.2f} s."
                )
                disturbance_recovery_announced = True
            request_without_disturbance = int(np.clip(
                base_requested_pwm
                + excitation_state["excitation_pwm_commanded"],
                -pwm_limit,
                pwm_limit,
            ))
            if (
                disturbance_state["disturbance_active"]
                and disturbance.output_mode == "fixed_override"
            ):
                requested_pwm = int(np.clip(
                    disturbance_state["disturbance_pwm_commanded"],
                    -pwm_limit,
                    pwm_limit,
                ))
            else:
                requested_pwm = int(np.clip(
                    request_without_disturbance
                    + disturbance_state["disturbance_pwm_commanded"],
                    -pwm_limit,
                    pwm_limit,
                ))
            excitation_pwm_applied_to_request = (
                request_without_disturbance - base_requested_pwm
            )
            disturbance_pwm_applied_to_request = (
                requested_pwm - request_without_disturbance
            )
            command_action = requested_pwm / 255.0
            sequence += 1
            link.send(f"PWM,{sequence},{requested_pwm}")
            pending_command = requested_pwm / 255.0
            rows.append({
                "host_elapsed_s": now - started,
                **sample,
                "policy_alpha_sign": policy_alpha_sign,
                "policy_alpha_rad": policy_alpha_rad,
                "policy_alpha_dot_rad_s": policy_alpha_dot_rad_s,
                "pending_command_observation": observed_pending_command,
                "policy_action": action,
                "base_command_action": base_command_action,
                "base_requested_pwm": base_requested_pwm,
                "command_action": command_action,
                "capture_slew_active": capture_slew_active,
                "theta_guard_warning_active": theta_guard_active,
                **excitation_state,
                "excitation_pwm_applied_to_request": excitation_pwm_applied_to_request,
                **disturbance_state,
                "disturbance_pwm_applied_to_request": disturbance_pwm_applied_to_request,
                "requested_pwm": requested_pwm,
            })

        if not stop_sent:
            stop_state = stop_and_verify(link)
            stop_sent = True
        if rows:
            if stop_state is not None:
                print(
                    "Verified stop state: "
                    f"armed={int(stop_state['armed'])}  "
                    f"PWM={stop_state['applied_pwm']}  "
                    f"fault={FAULT_NAMES.get(stop_state['fault'], stop_state['fault'])}"
                )
            print(f"Commissioning run ended: {termination_reason}")
    finally:
        link.close()
        if rows:
            path = write_log(
                rows,
                config,
                checkpoint_path,
                checkpoint_step,
                {
                    "termination_reason": termination_reason,
                    "mode": (
                        "upright-excitation"
                        if upright_excitation
                        else ("disturbance" if disturbance.enabled else "policy")
                    ),
                    "upright_excitation": config.get("upright_excitation"),
                    "excitation_summary": excitation.summary(),
                    "disturbance_test": config.get("disturbance_test"),
                    "disturbance_summary": disturbance.summary(),
                },
            )
            print(f"Hardware log saved: {path}")


def self_test(config: dict, checkpoint_path: Path) -> None:
    theta, alpha = calibrated_angles(
        int(config["theta_zero_count"]), int(config["alpha_upright_zero_count"]), config
    )
    # Down and upright are independently measured AS5600 references.  They need
    # not be exactly 2048 counts apart; accept the measured upright if it maps
    # within the same 5-degree calibration tolerance used during setup.
    if abs(theta) > 1e-12 or abs(alpha) > math.radians(5.0):
        raise AssertionError("Upright encoder conversion failed")
    theta, alpha = calibrated_angles(
        int(config["theta_zero_count"]), int(config["alpha_down_count"]), config
    )
    if abs(theta) > 1e-12 or abs(abs(alpha) - math.pi) > 1e-12:
        raise AssertionError("Downward encoder conversion failed")
    agent, training_config, checkpoint_step = load_actor(checkpoint_path)
    policy_alpha_sign = float(config.get("policy_alpha_sign", 1.0))
    if policy_alpha_sign not in (-1.0, 1.0):
        raise AssertionError("policy_alpha_sign must be either -1.0 or +1.0")
    observation = policy_observation(
        0.0, policy_alpha_sign * math.pi, 0.0, 0.0, training_config
    )
    action = agent.select_action(observation)
    if not math.isfinite(action) or not -1.0001 <= action <= 1.0001:
        raise AssertionError(f"Invalid actor output: {action}")
    print(json.dumps({
        "status": "PASS",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "policy_alpha_sign": policy_alpha_sign,
        "downward_observation": observation.tolist(),
        "downward_policy_action": action,
        "downward_unclipped_pwm": action * 255.0,
        "commissioning_pwm_limit": config["commissioning_pwm_limit"],
        "theta_guard_warning_deg": config["theta_guard_warning_deg"],
        "software_theta_limit_deg": config["software_theta_limit_deg"],
        "firmware_theta_limit_deg": config["firmware_theta_limit_deg"],
        "capture_action_slew_enabled": bool(
            config.get("capture_action_slew_enabled", False)
        ),
        "capture_action_max_step": config.get("capture_action_max_step"),
        "capture_enter_deg": config.get("capture_enter_deg"),
        "capture_exit_deg": config.get("capture_exit_deg"),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config_hardware_rpi5.json")
    parser.add_argument(
        "--mode",
        choices=(
            "self-test", "monitor", "safety-test", "direction-test",
            "policy", "upright-excitation", "disturbance",
        ),
        default="self-test",
    )
    parser.add_argument("--port", help="Override the COM port in the configuration")
    parser.add_argument("--duration", type=float, help="Override monitor or commissioning duration")
    parser.add_argument(
        "--direction-pwm",
        type=int,
        choices=(-60, 60),
        default=60,
        help="PWM sign for --mode direction-test (default: +60)",
    )
    parser.add_argument(
        "--disturbance-pwm",
        type=int,
        default=20,
        help=(
            "Signed PWM for --mode disturbance; the selected configuration "
            "defines additive or fixed-output mode and the safety maximum"
        ),
    )
    parser.add_argument(
        "--enter-to-arm",
        action="store_true",
        help=(
            "For disturbance batches, replace the typed RUN phrase with a "
            "reposition-and-press-Enter prompt"
        ),
    )
    args = parser.parse_args()

    if args.enter_to_arm and args.mode != "disturbance":
        parser.error("--enter-to-arm is allowed only with --mode disturbance")

    config = load_config(args.config)
    checkpoint_path = resolve_from_root(config["actor_file"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    port = resolve_serial_port(args.port or str(config["serial_port"])) if args.mode != "self-test" else str(config["serial_port"])
    if args.mode == "self-test":
        self_test(config, checkpoint_path)
    elif args.mode == "monitor":
        run_monitor(config, port, args.duration or 5.0)
    elif args.mode == "safety-test":
        run_safety_test(config, port)
    elif args.mode == "direction-test":
        run_direction_test(config, port, args.direction_pwm)
    else:
        run_policy(
            config,
            port,
            checkpoint_path,
            args.duration or float(config["commissioning_duration_s"]),
            upright_excitation=args.mode == "upright-excitation",
            disturbance_pwm=(
                args.disturbance_pwm if args.mode == "disturbance" else None
            ),
            enter_to_arm=args.enter_to_arm,
        )


if __name__ == "__main__":
    main()
