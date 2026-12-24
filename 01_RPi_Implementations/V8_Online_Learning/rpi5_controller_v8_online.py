"""Raspberry Pi 5 runtime for guarded V8 SAC evaluation and online collection."""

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


class PreflightError(RuntimeError):
    """A safe, retryable rejection before the motor has been armed."""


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


class NumpyActor:
    """Complete two-layer SAC actor; no PyTorch installation is required."""

    def __init__(self, actor_path: Path, seed: int | None = None):
        archive = np.load(actor_path)
        self.weights = {name: archive[name] for name in archive.files}
        self.rng = np.random.default_rng(seed)

    def policy_parameters(self, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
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
        if "log_std_weight" not in weights or "log_std_bias" not in weights:
            return mean, None
        log_std = np.clip(
            hidden_2 @ weights["log_std_weight"].T + weights["log_std_bias"],
            -20.0,
            2.0,
        )
        return mean, log_std

    def select_action(self, observation: np.ndarray) -> float:
        weights = self.weights
        mean, _ = self.policy_parameters(observation)
        action = np.tanh(mean) * weights["action_scale"] + weights["action_bias"]
        return float(action[0])

    def select_stochastic_action(
        self, observation: np.ndarray
    ) -> tuple[float, float, float, float]:
        weights = self.weights
        mean, log_std = self.policy_parameters(observation)
        if log_std is None:
            raise RuntimeError(
                "Online training requires a stochastic actor export with log_std weights."
            )
        pre_tanh = self.rng.normal(mean, np.exp(log_std))
        sampled = (
            np.tanh(pre_tanh) * weights["action_scale"] + weights["action_bias"]
        )
        deterministic = (
            np.tanh(mean) * weights["action_scale"] + weights["action_bias"]
        )
        return (
            float(sampled[0]),
            float(deterministic[0]),
            float(mean[0]),
            float(log_std[0]),
        )


def load_actor(actor_path: Path, seed: int | None = None) -> tuple[NumpyActor, dict, int]:
    metadata = json.loads(actor_path.with_suffix(".json").read_text(encoding="utf-8"))
    training_config = {
        "environment": {
            "theta_limit_deg": metadata["theta_limit_deg"],
            "theta_velocity_scale_deg_s": metadata["theta_velocity_scale_deg_s"],
            "alpha_velocity_scale_deg_s": metadata["alpha_velocity_scale_deg_s"],
        }
    }
    return NumpyActor(actor_path, seed=seed), training_config, int(metadata["checkpoint_step"])


def policy_observation(
    theta: float,
    alpha: float,
    theta_dot: float,
    alpha_dot: float,
    training_config: dict,
) -> np.ndarray:
    environment = training_config["environment"]
    theta_limit = math.radians(float(environment["theta_limit_deg"]))
    theta_velocity_scale = math.radians(
        float(environment.get("theta_velocity_scale_deg_s", 400.0))
    )
    alpha_velocity_scale = math.radians(
        float(environment.get("alpha_velocity_scale_deg_s", 800.0))
    )
    return np.asarray(
        [
            theta / theta_limit,
            math.sin(alpha),
            math.cos(alpha),
            theta_dot / theta_velocity_scale,
            alpha_dot / alpha_velocity_scale,
        ],
        dtype=np.float32,
    )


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
        raise PreflightError("Preflight failed: " + "; ".join(failures))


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
    episode_type: str,
    condition: str,
    exploration_seed: int | None,
    batch_enter_confirmed: bool = False,
) -> dict | None:
    if episode_type not in ("evaluation", "training"):
        raise ValueError("episode_type must be evaluation or training")
    if episode_type == "training" and exploration_seed is None:
        raise ValueError("Stochastic training requires an explicit exploration seed")
    agent, training_config, checkpoint_step = load_actor(
        checkpoint_path, seed=exploration_seed
    )
    actor_metadata = json.loads(
        checkpoint_path.with_suffix(".json").read_text(encoding="utf-8")
    )
    pwm_limit = int(config["commissioning_pwm_limit"])
    theta_limit = math.radians(float(config["software_theta_limit_deg"]))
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
    termination_reason = "not_started"
    stop_sent = False
    stop_state = None
    log_path: Path | None = None
    cleanup_error: Exception | None = None
    try:
        preflight = collect_samples(link, config, float(config["preflight_duration_s"]))
        print_sample(preflight[-1])
        verify_preflight(preflight, config)
        print(
            f"Preflight passed. This commissioning run is capped at +/-{pwm_limit} PWM, "
            f"+/-{config['software_theta_limit_deg']} deg, and {duration_s:.1f} s."
        )
        print(
            f"Episode type: {episode_type}; condition: {condition}; "
            f"exploration seed: {exploration_seed if exploration_seed is not None else 'none'}"
        )
        if batch_enter_confirmed:
            if episode_type != "training":
                raise ValueError("Batch Enter confirmation is only valid for training")
            print("Batch Enter confirmation received; preflight passed.")
        else:
            confirmation_text = (
                "RUN V8 ONLINE TRAINING"
                if episode_type == "training"
                else "RUN V8 EVALUATION"
            )
            confirmation = input(
                f"Type {confirmation_text} to arm the motor: "
            ).strip()
            if confirmation != confirmation_text:
                print("Not armed.")
                return None

        link.send("STOP")
        wait_for_message(link, "STOP,USER")
        link.send("RESET")
        wait_for_message(link, "RESET,OK")
        link.send("ARM")
        wait_for_message(link, "ARMED")
        sequence = 0
        link.send("PWM,0,0")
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
                    termination_reason = "serial_stale"
                    raise RuntimeError("Telemetry became stale; STOP sent.")
                continue
            last_data_time = now
            sample = enriched_sample(raw, estimator, config)
            if sample["fault"] != 0:
                termination_reason = {
                    1: "watchdog",
                    2: "firmware_theta_limit",
                    3: "encoder_fault",
                }.get(sample["fault"], "firmware_fault")
                rows.append({
                    "host_elapsed_s": now - started,
                    **sample,
                    "policy_alpha_sign": policy_alpha_sign,
                    "policy_alpha_rad": policy_alpha_sign * sample["alpha_rad"],
                    "policy_alpha_dot_rad_s": (
                        policy_alpha_sign * sample["alpha_dot_rad_s"]
                    ),
                    "policy_mode": episode_type,
                    "policy_action": None,
                    "policy_deterministic_action": None,
                    "policy_mean_pre_tanh": None,
                    "policy_log_std": None,
                    "command_action": None,
                    "capture_slew_active": False,
                    "requested_pwm": 0,
                    "terminal_event": True,
                    "termination_reason": termination_reason,
                })
                raise RuntimeError(
                    f"Firmware fault: {FAULT_NAMES.get(sample['fault'], sample['fault'])}"
                )
            if not sample["armed"]:
                termination_reason = "unexpected_disarm"
                rows.append({
                    "host_elapsed_s": now - started,
                    **sample,
                    "policy_alpha_sign": policy_alpha_sign,
                    "policy_alpha_rad": policy_alpha_sign * sample["alpha_rad"],
                    "policy_alpha_dot_rad_s": (
                        policy_alpha_sign * sample["alpha_dot_rad_s"]
                    ),
                    "policy_mode": episode_type,
                    "policy_action": None,
                    "policy_deterministic_action": None,
                    "policy_mean_pre_tanh": None,
                    "policy_log_std": None,
                    "command_action": None,
                    "capture_slew_active": False,
                    "requested_pwm": 0,
                    "terminal_event": True,
                    "termination_reason": termination_reason,
                })
                raise RuntimeError("Firmware did not arm or disarmed unexpectedly.")
            if abs(sample["theta_rad"]) >= theta_limit:
                termination_reason = "software_theta_limit"
                rows.append({
                    "host_elapsed_s": now - started,
                    **sample,
                    "policy_alpha_sign": policy_alpha_sign,
                    "policy_alpha_rad": policy_alpha_sign * sample["alpha_rad"],
                    "policy_alpha_dot_rad_s": (
                        policy_alpha_sign * sample["alpha_dot_rad_s"]
                    ),
                    "policy_mode": episode_type,
                    "policy_action": None,
                    "policy_deterministic_action": None,
                    "policy_mean_pre_tanh": None,
                    "policy_log_std": None,
                    "command_action": None,
                    "capture_slew_active": False,
                    "requested_pwm": 0,
                    "terminal_event": True,
                    "termination_reason": termination_reason,
                })
                stop_state = stop_and_verify(link)
                stop_sent = True
                print("Software theta limit reached: STOP acknowledged; Nano disarmed at PWM 0.")
                break

            policy_alpha_rad = policy_alpha_sign * sample["alpha_rad"]
            policy_alpha_dot_rad_s = policy_alpha_sign * sample["alpha_dot_rad_s"]
            observation = policy_observation(
                sample["theta_rad"], policy_alpha_rad,
                sample["theta_dot_rad_s"], policy_alpha_dot_rad_s,
                training_config,
            )
            if episode_type == "training":
                (
                    action,
                    deterministic_action,
                    policy_mean_pre_tanh,
                    policy_log_std,
                ) = agent.select_stochastic_action(observation)
            else:
                action = agent.select_action(observation)
                deterministic_action = action
                mean, log_std = agent.policy_parameters(observation)
                policy_mean_pre_tanh = float(mean[0])
                policy_log_std = None if log_std is None else float(log_std[0])
            command_action, capture_slew_active = action_limiter.update(
                action, policy_alpha_rad
            )
            requested_pwm = int(round(np.clip(
                command_action * 255.0, -pwm_limit, pwm_limit
            )))
            sequence += 1
            link.send(f"PWM,{sequence},{requested_pwm}")
            rows.append({
                "host_elapsed_s": now - started,
                **sample,
                "policy_alpha_sign": policy_alpha_sign,
                "policy_alpha_rad": policy_alpha_rad,
                "policy_alpha_dot_rad_s": policy_alpha_dot_rad_s,
                "policy_mode": episode_type,
                "policy_action": action,
                "policy_deterministic_action": deterministic_action,
                "policy_mean_pre_tanh": policy_mean_pre_tanh,
                "policy_log_std": policy_log_std,
                "command_action": command_action,
                "capture_slew_active": capture_slew_active,
                "requested_pwm": requested_pwm,
                "terminal_event": False,
                "termination_reason": "",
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
        if not stop_sent:
            try:
                stop_state = stop_and_verify(link)
                stop_sent = True
            except Exception as exc:
                cleanup_error = exc
                try:
                    link.send("STOP")
                except Exception:
                    pass
        link.close()
        if rows:
            log_path = write_log(
                rows,
                config,
                checkpoint_path,
                checkpoint_step,
                {
                    "termination_reason": termination_reason,
                    "episode_type": episode_type,
                    "include_in_training_replay": episode_type == "training",
                    "condition": condition,
                    "exploration_seed": exploration_seed,
                    "actor_format": actor_metadata.get("format"),
                    "actor_sha256": actor_metadata.get("actor_sha256"),
                    "online_update_count": actor_metadata.get(
                        "online_update_count", 0
                    ),
                    "terminal_observation_logged": bool(
                        rows[-1].get("terminal_event", False)
                    ),
                },
            )
            print(f"Hardware log saved: {log_path}")
        if cleanup_error is not None:
            raise RuntimeError(
                "STOP cleanup could not verify a disarmed PWM=0 state."
            ) from cleanup_error

    if log_path is None:
        return None
    return {
        "csv": str(log_path),
        "json": str(log_path.with_suffix(".json")),
        "samples": len(rows),
        "termination_reason": termination_reason,
        "condition": condition,
        "exploration_seed": exploration_seed,
        "verified_stop": None if stop_state is None else {
            "armed": bool(stop_state["armed"]),
            "applied_pwm": int(stop_state["applied_pwm"]),
            "fault": int(stop_state["fault"]),
        },
    }


def write_batch_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_training_batch(
    config: dict,
    port: str,
    checkpoint_path: Path,
    duration_s: float,
    condition: str,
    start_seed: int,
    episode_count: int,
) -> None:
    if start_seed < 0:
        raise ValueError("start_seed must be nonnegative")
    if episode_count < 0:
        raise ValueError("episodes must be zero (unlimited) or positive")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    manifest_path = HERE / "hardware_logs" / f"online_batch_{stamp}.json"
    manifest = {
        "created_local_time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "mode": "batch-training",
        "checkpoint": str(checkpoint_path),
        "configuration": config,
        "condition": condition,
        "duration_s": float(duration_s),
        "start_seed": int(start_seed),
        "requested_episode_count": int(episode_count),
        "episodes": [],
        "preflight_rejections": [],
        "status": "running",
    }
    write_batch_manifest(manifest_path, manifest)
    print(f"Batch manifest: {manifest_path}")
    print("During motion, pressing Enter remains the emergency stop.")

    completed = 0
    while episode_count == 0 or completed < episode_count:
        seed = start_seed + completed
        response = input(
            f"\nRealign theta to zero and let alpha hang downward for seed {seed}.\n"
            "Press Enter when ready, or type Q then Enter to finish: "
        ).strip().lower()
        if response in {"q", "quit", "stop"}:
            manifest["status"] = "stopped_by_user"
            break
        if response:
            print("Input not recognized; motor remains disarmed.")
            continue

        try:
            result = run_policy(
                config,
                port,
                checkpoint_path,
                duration_s,
                "training",
                condition,
                seed,
                batch_enter_confirmed=True,
            )
        except KeyboardInterrupt:
            manifest["status"] = "interrupted"
            write_batch_manifest(manifest_path, manifest)
            print("\nBatch interrupted; the controller STOP cleanup has run.")
            return
        except PreflightError as exc:
            rejection = {
                "local_time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                "exploration_seed": int(seed),
                "reason": str(exc),
            }
            manifest["preflight_rejections"].append(rejection)
            manifest["status"] = "running"
            write_batch_manifest(manifest_path, manifest)
            print(f"{exc}")
            print(
                "Motor remains disarmed. Realign the apparatus; "
                f"the waiting prompt will retry seed {seed}."
            )
            continue
        except Exception as exc:
            manifest["status"] = "episode_error"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            write_batch_manifest(manifest_path, manifest)
            print(f"Batch stopped after episode error: {exc}")
            return

        if result is None:
            manifest["status"] = "episode_not_run"
            write_batch_manifest(manifest_path, manifest)
            print("Batch stopped because the episode did not run.")
            return

        safe = result.get("verified_stop")
        if safe is None or safe["armed"] or safe["applied_pwm"] != 0:
            manifest["status"] = "stop_verification_failed"
            manifest["episodes"].append(result)
            write_batch_manifest(manifest_path, manifest)
            raise RuntimeError("Batch stopped: verified disarmed PWM=0 state is missing")

        manifest["episodes"].append(result)
        completed += 1
        manifest["completed_episode_count"] = completed
        manifest["status"] = "running"
        write_batch_manifest(manifest_path, manifest)
        print(
            f"Batch progress: {completed}/"
            f"{'unlimited' if episode_count == 0 else episode_count}; "
            f"seed {seed} saved separately."
        )

    if manifest["status"] == "running":
        manifest["status"] = "complete"
    manifest["completed_episode_count"] = completed
    write_batch_manifest(manifest_path, manifest)
    print(f"Batch ended: {manifest['status']}")
    print(f"Batch manifest saved: {manifest_path}")


def self_test(config: dict, checkpoint_path: Path) -> None:
    theta, alpha = calibrated_angles(
        int(config["theta_zero_count"]), int(config["alpha_upright_zero_count"]), config
    )
    if abs(theta) > 1e-12 or abs(alpha) > math.radians(0.5):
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
    mean, log_std = agent.policy_parameters(observation)
    if log_std is None or not np.isfinite(log_std).all():
        raise AssertionError("Online actor is missing a finite SAC log_std head")
    print(json.dumps({
        "status": "PASS",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "policy_alpha_sign": policy_alpha_sign,
        "downward_observation": observation.tolist(),
        "downward_policy_action": action,
        "downward_policy_mean_pre_tanh": float(mean[0]),
        "downward_policy_log_std": float(log_std[0]),
        "downward_unclipped_pwm": action * 255.0,
        "commissioning_pwm_limit": config["commissioning_pwm_limit"],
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
            "self-test", "monitor", "safety-test", "direction-test", "policy",
            "batch-training",
        ),
        default="self-test",
    )
    parser.add_argument("--port", help="Override the COM port in the configuration")
    parser.add_argument("--duration", type=float, help="Override monitor or commissioning duration")
    parser.add_argument(
        "--episode-type",
        choices=("evaluation", "training"),
        default="evaluation",
        help="Evaluation is deterministic; training samples the SAC policy",
    )
    parser.add_argument(
        "--condition",
        help="Replay condition label; defaults to config online_condition",
    )
    parser.add_argument(
        "--exploration-seed",
        type=int,
        help="Required for reproducible stochastic training episodes",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        help="First exploration seed for --mode batch-training",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Batch episode count; use 0 to continue until Q is entered (default: 5)",
    )
    parser.add_argument(
        "--direction-pwm",
        type=int,
        choices=(-60, 60),
        default=60,
        help="PWM sign for --mode direction-test (default: +60)",
    )
    args = parser.parse_args()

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
    elif args.mode == "batch-training":
        if args.start_seed is None:
            parser.error("--mode batch-training requires --start-seed")
        run_training_batch(
            config,
            port,
            checkpoint_path,
            args.duration or float(config["commissioning_duration_s"]),
            args.condition or str(config.get("online_condition", "unspecified")),
            args.start_seed,
            args.episodes,
        )
    else:
        run_policy(
            config,
            port,
            checkpoint_path,
            args.duration or float(config["commissioning_duration_s"]),
            args.episode_type,
            args.condition or str(config.get("online_condition", "unspecified")),
            args.exploration_seed,
        )


if __name__ == "__main__":
    main()
