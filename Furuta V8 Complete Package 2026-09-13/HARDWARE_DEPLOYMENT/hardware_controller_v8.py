"""Motor-off monitor and conservative V8 SAC hardware commissioning controller."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sac_agent import SACAgent  # noqa: E402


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
    return path if path.is_absolute() else ROOT / path


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "firmware_id", "serial_port", "baud_rate", "control_hz",
        "theta_zero_count", "theta_direction", "alpha_down_count",
        "alpha_clockwise_sign", "software_theta_limit_deg",
        "commissioning_pwm_limit", "checkpoint",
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


def load_actor(checkpoint_path: Path) -> tuple[SACAgent, dict, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    training_config = checkpoint["config"]
    agent_config = training_config["agent"]
    agent = SACAgent(
        state_dim=5,
        action_dim=1,
        action_low=np.array([-1.0], dtype=np.float32),
        action_high=np.array([1.0], dtype=np.float32),
        hidden_dim=int(agent_config["hidden_dim"]),
        learning_rate=float(agent_config["learning_rate"]),
        gamma=float(agent_config["gamma"]),
        tau=float(agent_config["tau"]),
        alpha_learning_rate=float(agent_config["alpha_learning_rate"]),
    )
    agent.actor.load_state_dict(checkpoint["agent"]["actor"])
    agent.actor.eval()
    return agent, training_config, int(checkpoint["global_step"])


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
    def __init__(self, port: str, baud_rate: int, expected_firmware_id: str):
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
        time.sleep(2.0)  # Nano resets when the serial port opens.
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
        raise RuntimeError("No telemetry received from the Nano.")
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


def write_log(rows: list[dict], config: dict, checkpoint_path: Path, checkpoint_step: int) -> Path:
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
    }
    csv_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return csv_path


def run_monitor(config: dict, port: str, duration_s: float) -> None:
    link = FirmwareLink(port, config["baud_rate"], config["firmware_id"])
    try:
        samples = collect_samples(link, config, duration_s)
        print_sample(samples[-1])
        print(f"Received {len(samples)} samples in {duration_s:.1f} s (motor disabled).")
    finally:
        link.close()


def run_policy(config: dict, port: str, checkpoint_path: Path, duration_s: float) -> None:
    agent, training_config, checkpoint_step = load_actor(checkpoint_path)
    pwm_limit = int(config["commissioning_pwm_limit"])
    theta_limit = math.radians(float(config["software_theta_limit_deg"]))
    link = FirmwareLink(port, config["baud_rate"], config["firmware_id"])
    rows: list[dict] = []
    estimator = VelocityEstimator(float(config["velocity_filter_cutoff_hz"]))
    try:
        preflight = collect_samples(link, config, float(config["preflight_duration_s"]))
        print_sample(preflight[-1])
        verify_preflight(preflight, config)
        print(
            f"Preflight passed. This commissioning run is capped at +/-{pwm_limit} PWM, "
            f"+/-{config['software_theta_limit_deg']} deg, and {duration_s:.1f} s."
        )
        confirmation = input("Type RUN V8 COMMISSIONING to arm the motor: ").strip()
        if confirmation != "RUN V8 COMMISSIONING":
            print("Not armed.")
            return

        link.send("STOP")
        time.sleep(0.05)
        link.send("RESET")
        time.sleep(0.05)
        link.send("ARM")
        sequence = 0
        link.send("PWM,0,0")
        started = time.perf_counter()
        last_data_time = started

        while time.perf_counter() - started < duration_s:
            line = link.readline()
            now = time.perf_counter()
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
                raise RuntimeError("Software theta limit reached; STOP sent.")

            observation = policy_observation(
                sample["theta_rad"], sample["alpha_rad"],
                sample["theta_dot_rad_s"], sample["alpha_dot_rad_s"],
                training_config,
            )
            action = float(agent.select_action(observation, evaluate=True)[0])
            requested_pwm = int(round(np.clip(action * 255.0, -pwm_limit, pwm_limit)))
            sequence += 1
            link.send(f"PWM,{sequence},{requested_pwm}")
            rows.append({
                "host_elapsed_s": now - started,
                **sample,
                "policy_action": action,
                "requested_pwm": requested_pwm,
            })

        link.send("STOP")
        if rows:
            print_sample(rows[-1])
            print("Commissioning run complete.")
    finally:
        link.close()
        if rows:
            path = write_log(rows, config, checkpoint_path, checkpoint_step)
            print(f"Hardware log saved: {path}")


def self_test(config: dict, checkpoint_path: Path) -> None:
    theta, alpha = calibrated_angles(
        int(config["theta_zero_count"]), int(config["alpha_upright_zero_count"]), config
    )
    if abs(theta) > 1e-12 or abs(alpha) > 1e-12:
        raise AssertionError("Upright encoder conversion failed")
    theta, alpha = calibrated_angles(
        int(config["theta_zero_count"]), int(config["alpha_down_count"]), config
    )
    if abs(theta) > 1e-12 or abs(abs(alpha) - math.pi) > 1e-12:
        raise AssertionError("Downward encoder conversion failed")
    agent, training_config, checkpoint_step = load_actor(checkpoint_path)
    observation = policy_observation(0.0, math.pi, 0.0, 0.0, training_config)
    action = float(agent.select_action(observation, evaluate=True)[0])
    if not math.isfinite(action) or not -1.0001 <= action <= 1.0001:
        raise AssertionError(f"Invalid actor output: {action}")
    print(json.dumps({
        "status": "PASS",
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint_step,
        "downward_observation": observation.tolist(),
        "downward_policy_action": action,
        "downward_unclipped_pwm": action * 255.0,
        "commissioning_pwm_limit": config["commissioning_pwm_limit"],
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config_hardware_v8.json")
    parser.add_argument("--mode", choices=("self-test", "monitor", "policy"), default="self-test")
    parser.add_argument("--port", help="Override the COM port in the configuration")
    parser.add_argument("--duration", type=float, help="Override monitor or commissioning duration")
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint_path = resolve_from_root(config["checkpoint"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    port = args.port or str(config["serial_port"])
    if args.mode == "self-test":
        self_test(config, checkpoint_path)
    elif args.mode == "monitor":
        run_monitor(config, port, args.duration or 5.0)
    else:
        run_policy(
            config,
            port,
            checkpoint_path,
            args.duration or float(config["commissioning_duration_s"]),
        )


if __name__ == "__main__":
    main()
