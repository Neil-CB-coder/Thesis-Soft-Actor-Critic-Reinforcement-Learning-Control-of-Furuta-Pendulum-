"""Safe Raspberry Pi collector for V13 unweighted plant identification."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import select
import sys
import time
from typing import Any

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

PROFILES: dict[str, dict[str, Any]] = {
    "stationary": {
        "powered": False,
        "duration_s": 10.0,
        "preflight": "down",
        "description": "Motor-off stationary noise recording; arm centered and pendulum down.",
        "segments": [],
    },
    "passive_side_a": {
        "powered": False,
        "duration_s": 10.0,
        "preflight": "displaced",
        "description": "Motor-off free decay; hold the pendulum about 30 degrees from down on side A, press Enter, then release.",
        "segments": [],
    },
    "passive_side_b": {
        "powered": False,
        "duration_s": 10.0,
        "preflight": "displaced",
        "description": "Motor-off free decay; hold the pendulum about 30 degrees from down on side B, press Enter, then release.",
        "segments": [],
    },
    "p60": {"powered": True, "duration_s": 4.0, "preflight": "down", "description": "+60 PWM single-pulse actuator trial.", "segments": [[0.75, 0.90, 60]]},
    "n60": {"powered": True, "duration_s": 4.0, "preflight": "down", "description": "-60 PWM single-pulse actuator trial.", "segments": [[0.75, 0.90, -60]]},
    "p80": {"powered": True, "duration_s": 4.0, "preflight": "down", "description": "+80 PWM single-pulse actuator trial.", "segments": [[0.75, 0.90, 80]]},
    "n80": {"powered": True, "duration_s": 4.0, "preflight": "down", "description": "-80 PWM single-pulse actuator trial.", "segments": [[0.75, 0.90, -80]]},
    "p100": {"powered": True, "duration_s": 4.0, "preflight": "down", "description": "+100 PWM single-pulse actuator trial.", "segments": [[0.75, 0.90, 100]]},
    "n100": {"powered": True, "duration_s": 4.0, "preflight": "down", "description": "-100 PWM single-pulse actuator trial.", "segments": [[0.75, 0.90, -100]]},
    "delay_short": {"powered": True, "duration_s": 6.0, "preflight": "down", "description": "Delay profile: +100 pulse followed by early -100 pulse.", "segments": [[0.75, 0.95, 100], [1.50, 1.70, -100]]},
    "delay_reference": {"powered": True, "duration_s": 6.0, "preflight": "down", "description": "Delay profile: +100 pulse followed by reference -100 pulse.", "segments": [[0.75, 0.95, 100], [2.00, 2.20, -100]]},
    "delay_long": {"powered": True, "duration_s": 6.0, "preflight": "down", "description": "Delay profile: +100 pulse followed by late -100 pulse.", "segments": [[0.75, 0.95, 100], [2.50, 2.70, -100]]},
    "validation": {"powered": True, "duration_s": 6.0, "preflight": "down", "description": "Held-out validation sequence; never use this trial for fitting.", "segments": [[0.75, 0.90, 90], [1.75, 1.95, -75], [2.75, 2.90, 70]]},
}


def wrap_count(delta: int) -> int:
    return (int(delta) + 2048) % 4096 - 2048


def wrap_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "firmware_id", "serial_port", "baud_rate", "control_hz", "command_hz",
        "theta_zero_count", "theta_direction", "alpha_upright_zero_count",
        "alpha_down_count", "alpha_clockwise_sign", "software_theta_limit_deg",
        "velocity_filter_cutoff_hz", "output_directory",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing calibration configuration keys: {sorted(missing)}")
    if not 0.0 < float(config["software_theta_limit_deg"]) <= 30.0:
        raise ValueError("Calibration software theta limit must be in (0, 30] degrees")
    if float(config["command_hz"]) < 20.0:
        raise ValueError("command_hz must be at least 20 Hz to satisfy the Nano watchdog")
    return config


def resolve_serial_port(configured: str) -> str:
    if configured.lower() != "auto":
        return configured
    by_id = sorted(Path("/dev/serial/by-id").glob("*"))
    if len(by_id) == 1:
        return str(by_id[0])
    if len(by_id) > 1:
        raise RuntimeError("Multiple serial devices found; pass --port with the Nano path")
    candidates = sorted(Path("/dev").glob("ttyUSB*")) + sorted(Path("/dev").glob("ttyACM*"))
    if len(candidates) == 1:
        return str(candidates[0])
    if not candidates:
        raise RuntimeError("No Nano USB serial device found")
    raise RuntimeError("Multiple serial devices found; pass --port with the Nano path")


def calibrated_angles(theta_raw: int, alpha_raw: int, config: dict[str, Any]) -> tuple[float, float]:
    scale = 2.0 * math.pi / float(config.get("encoder_counts_per_revolution", 4096))
    theta = float(config["theta_direction"]) * wrap_count(theta_raw - int(config["theta_zero_count"])) * scale
    alpha = wrap_pi(math.pi + float(config["alpha_clockwise_sign"]) * wrap_count(alpha_raw - int(config["alpha_down_count"])) * scale)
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
            self.previous_theta = theta
            self.previous_alpha = alpha
            return 0.0, 0.0
        elapsed_us = (int(device_us) - self.previous_device_us) & 0xFFFFFFFF
        dt = elapsed_us * 1e-6
        if dt < 0.004 or dt > 0.05:
            self.previous_device_us = int(device_us)
            self.previous_theta = theta
            self.previous_alpha = alpha
            self.theta_dot = 0.0
            self.alpha_dot = 0.0
            return 0.0, 0.0
        raw_theta_dot = wrap_pi(theta - self.previous_theta) / dt
        raw_alpha_dot = wrap_pi(alpha - self.previous_alpha) / dt
        smoothing = 1.0 - math.exp(-2.0 * math.pi * self.cutoff_hz * dt)
        self.theta_dot += smoothing * (raw_theta_dot - self.theta_dot)
        self.alpha_dot += smoothing * (raw_alpha_dot - self.alpha_dot)
        self.previous_device_us = int(device_us)
        self.previous_theta = theta
        self.previous_alpha = alpha
        return self.theta_dot, self.alpha_dot


def parse_data(line: str) -> dict[str, Any] | None:
    fields = line.strip().split(",")
    if len(fields) != 8 or fields[0] != "DATA":
        return None
    return {
        "device_us": int(fields[1]), "theta_raw": int(fields[2]),
        "alpha_raw": int(fields[3]), "applied_pwm": int(fields[4]),
        "armed": bool(int(fields[5])), "fault": int(fields[6]),
        "sequence": int(fields[7]),
    }


class FirmwareLink:
    def __init__(self, port: str, config: dict[str, Any]):
        try:
            import serial
        except ImportError as error:
            raise RuntimeError("pyserial is required: pip install -r requirements-rpi5.txt") from error
        self.serial = serial.Serial(port=port, baudrate=int(config["baud_rate"]), timeout=0.03, write_timeout=0.03)
        time.sleep(float(config.get("serial_open_delay_s", 2.0)))
        self.serial.reset_input_buffer()
        self.send("INFO")
        deadline = time.perf_counter() + 1.0
        response = ""
        while time.perf_counter() < deadline:
            response = self.readline()
            if response.startswith("READY,"):
                break
        expected = f"READY,{config['firmware_id']},{config['theta_zero_count']},{int(config['theta_direction'])},{config['alpha_down_count']},"
        if not response.startswith(expected):
            self.close()
            raise RuntimeError(f"Firmware/config mismatch: {response!r}; expected prefix {expected!r}")

    def send(self, command: str) -> None:
        self.serial.write((command + "\n").encode("ascii"))
        self.serial.flush()

    def readline(self) -> str:
        return self.serial.readline().decode("ascii", errors="replace").strip()

    def discard_input(self) -> None:
        """Discard telemetry buffered before the next timed acquisition."""
        self.serial.reset_input_buffer()

    def close(self) -> None:
        if self.serial.is_open:
            try:
                self.send("STOP")
            except Exception:
                pass
            self.serial.close()


def enrich(raw: dict[str, Any], estimator: VelocityEstimator, config: dict[str, Any]) -> dict[str, Any]:
    theta, alpha = calibrated_angles(raw["theta_raw"], raw["alpha_raw"], config)
    theta_dot, alpha_dot = estimator.update(raw["device_us"], theta, alpha)
    return {
        **raw,
        "theta_rad": theta, "alpha_rad": alpha,
        "theta_dot_rad_s": theta_dot, "alpha_dot_rad_s": alpha_dot,
        "theta_deg": math.degrees(theta), "alpha_deg": math.degrees(alpha),
        "theta_dot_deg_s": math.degrees(theta_dot), "alpha_dot_deg_s": math.degrees(alpha_dot),
    }


def read_for(link: FirmwareLink, config: dict[str, Any], duration_s: float) -> list[dict[str, Any]]:
    estimator = VelocityEstimator(float(config["velocity_filter_cutoff_hz"]))
    rows: list[dict[str, Any]] = []
    link.send("STREAM")
    link.discard_input()
    started = time.perf_counter()
    while time.perf_counter() - started < duration_s:
        raw = parse_data(link.readline())
        if raw is not None:
            row = enrich(raw, estimator, config)
            row["host_elapsed_s"] = time.perf_counter() - started
            row["requested_pwm"] = 0
            rows.append(row)
    if not rows:
        raise RuntimeError("No telemetry received from the Nano")
    return rows


def wait_for_message(link: FirmwareLink, prefix: str, timeout_s: float = 1.0) -> str:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        line = link.readline()
        if line.startswith(prefix):
            return line
    raise RuntimeError(f"Timed out waiting for {prefix!r}")


def stop_and_verify(link: FirmwareLink, timeout_s: float = 1.0) -> dict[str, Any]:
    link.send("STOP")
    saw_ack = False
    safe_state = None
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        line = link.readline()
        if line.startswith("STOP,USER"):
            saw_ack = True
        raw = parse_data(line)
        if raw is not None and not raw["armed"] and raw["applied_pwm"] == 0:
            safe_state = raw
        if saw_ack and safe_state is not None:
            return safe_state
    raise RuntimeError("STOP verification failed")


def enter_stop_requested() -> bool:
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    except (OSError, ValueError):
        return False
    if not readable:
        return False
    sys.stdin.readline()
    return True


def print_sample(row: dict[str, Any]) -> None:
    print(
        f"theta={row['theta_deg']:8.3f} deg  alpha={row['alpha_deg']:8.3f} deg  "
        f"theta_dot={row['theta_dot_deg_s']:8.2f} deg/s  alpha_dot={row['alpha_dot_deg_s']:8.2f} deg/s  "
        f"PWM={row['applied_pwm']:4d} fault={FAULT_NAMES.get(row['fault'], row['fault'])}"
    )


def verify_down_preflight(rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    theta = np.asarray([r["theta_deg"] for r in rows], dtype=float)
    alpha = np.unwrap(np.asarray([r["alpha_rad"] for r in rows], dtype=float))
    last = rows[-1]
    failures = []
    if abs(last["theta_deg"]) > float(config.get("preflight_theta_deg", 3.0)):
        failures.append("theta is not centered")
    if abs(abs(last["alpha_deg"]) - 180.0) > float(config.get("preflight_alpha_down_error_deg", 10.0)):
        failures.append("pendulum is not downward")
    if np.ptp(theta) > float(config.get("preflight_theta_motion_deg", 1.0)):
        failures.append("theta is moving")
    if math.degrees(float(np.ptp(alpha))) > float(config.get("preflight_alpha_motion_deg", 2.0)):
        failures.append("alpha is moving")
    if last["fault"] != 0:
        failures.append(f"firmware fault {FAULT_NAMES.get(last['fault'], last['fault'])}")
    if failures:
        raise RuntimeError("Preflight failed: " + "; ".join(failures))


def verify_displaced_pose(rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    last = rows[-1]
    offset = abs(abs(last["alpha_deg"]) - 180.0)
    if abs(last["theta_deg"]) > 5.0:
        raise RuntimeError("Passive trial requires theta within 5 degrees of center")
    if not float(config["passive_offset_min_deg"]) <= offset <= float(config["passive_offset_max_deg"]):
        raise RuntimeError(f"Passive trial requires alpha 20-60 degrees from down; measured offset {offset:.2f} degrees")


def requested_pwm(profile: dict[str, Any], elapsed_s: float) -> int:
    for start_s, end_s, pwm in profile["segments"]:
        if float(start_s) <= elapsed_s < float(end_s):
            return int(pwm)
    return 0


def collect_powered(link: FirmwareLink, config: dict[str, Any], profile: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    link.discard_input()
    link.send("STOP")
    wait_for_message(link, "STOP,USER")
    link.send("RESET")
    wait_for_message(link, "RESET,OK")
    link.send("ARM")
    wait_for_message(link, "ARMED")
    estimator = VelocityEstimator(float(config["velocity_filter_cutoff_hz"]))
    rows: list[dict[str, Any]] = []
    sequence = 0
    command_period = 1.0 / float(config["command_hz"])
    started = time.perf_counter()
    next_command = started
    last_data_time = started
    termination = "duration_complete"
    print("EMERGENCY STOP READY: press Enter at any time.")
    try:
        while time.perf_counter() - started < float(profile["duration_s"]):
            now = time.perf_counter()
            elapsed = now - started
            if enter_stop_requested():
                termination = "user_stop"
                break
            command = requested_pwm(profile, elapsed)
            if now >= next_command:
                sequence += 1
                link.send(f"PWM,{sequence},{command}")
                next_command += command_period
                if next_command < now:
                    next_command = now + command_period
            line = link.readline()
            if line.startswith("FAULT,"):
                termination = line.lower().replace(",", "_")
                break
            raw = parse_data(line)
            if raw is None:
                if now - last_data_time > float(config["serial_stale_timeout_s"]):
                    termination = "serial_stale"
                    break
                continue
            last_data_time = now
            row = enrich(raw, estimator, config)
            row["host_elapsed_s"] = elapsed
            row["requested_pwm"] = command
            rows.append(row)
            if abs(row["theta_deg"]) >= float(config["software_theta_limit_deg"]):
                termination = "software_theta_limit"
                break
            if row["fault"] != 0:
                termination = f"firmware_{FAULT_NAMES.get(row['fault'], row['fault']).lower()}"
                break
    finally:
        try:
            stop_and_verify(link)
        except Exception as error:
            print(f"WARNING: STOP verification failed: {error}", file=sys.stderr)
            termination = f"{termination};stop_verification_failed"
    return rows, termination


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


CSV_FIELDS = [
    "host_elapsed_s", "device_us", "theta_raw", "alpha_raw", "theta_rad", "alpha_rad",
    "theta_dot_rad_s", "alpha_dot_rad_s", "theta_deg", "alpha_deg",
    "theta_dot_deg_s", "alpha_dot_deg_s", "requested_pwm", "applied_pwm",
    "armed", "fault", "sequence",
]


def save_run(config_path: Path, config: dict[str, Any], name: str, profile: dict[str, Any], rows: list[dict[str, Any]], termination: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = Path(config["output_directory"])
    if not root.is_absolute():
        root = HERE / root
    destination = root / f"{name}_{stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    csv_path = destination / "trial.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in CSV_FIELDS})
    metadata = {
        "profile": name,
        "description": profile["description"],
        "powered": profile["powered"],
        "segments": profile["segments"],
        "planned_duration_s": profile["duration_s"],
        "termination_reason": termination,
        "complete": termination == "duration_complete",
        "sample_count": len(rows),
        "configuration": config,
        "config_sha256": sha256(config_path),
        "collector_sha256": sha256(Path(__file__).resolve()),
        "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return destination


def run_self_test(config: dict[str, Any]) -> None:
    theta, alpha_down = calibrated_angles(int(config["theta_zero_count"]), int(config["alpha_down_count"]), config)
    _, alpha_up = calibrated_angles(int(config["theta_zero_count"]), int(config["alpha_upright_zero_count"]), config)
    if abs(theta) > 1e-12 or abs(abs(alpha_down) - math.pi) > 1e-12 or abs(alpha_up) > math.radians(0.5):
        raise AssertionError("Encoder calibration conversion failed")
    for name, profile in PROFILES.items():
        if profile["powered"]:
            for start, end, pwm in profile["segments"]:
                if not 0.0 <= start < end <= profile["duration_s"] or abs(pwm) > 100:
                    raise AssertionError(f"Unsafe profile definition: {name}")
    print(json.dumps({"status": "PASS", "theta_zero_count": config["theta_zero_count"], "alpha_down_count": config["alpha_down_count"], "alpha_upright_zero_count": config["alpha_upright_zero_count"], "software_theta_limit_deg": config["software_theta_limit_deg"], "profile_count": len(PROFILES)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config_v13_calibration.json")
    parser.add_argument("--port", default=None)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("self-test")
    monitor_parser = sub.add_parser("monitor")
    monitor_parser.add_argument("--duration", type=float, default=5.0)
    record_parser = sub.add_parser("record")
    record_parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    if args.mode == "self-test":
        run_self_test(config)
        return

    port = args.port or resolve_serial_port(str(config["serial_port"]))
    link = FirmwareLink(port, config)
    try:
        if args.mode == "monitor":
            rows = read_for(link, config, float(args.duration))
            for row in rows[::max(1, int(config["control_hz"] // 5))]:
                print_sample(row)
            print(f"Received {len(rows)} samples in {args.duration:.1f} s (motor disabled).")
            return

        profile = PROFILES[args.profile]
        print(profile["description"])
        if profile["preflight"] == "down":
            preflight = read_for(link, config, float(config.get("preflight_duration_s", 1.5)))
            print_sample(preflight[-1])
            verify_down_preflight(preflight, config)
        else:
            print("Hold the pendulum 20-60 degrees away from down with theta centered.")
            input("Press Enter and KEEP HOLDING during the 0.5-second pose check: ")
            preflight = read_for(link, config, 0.5)
            print_sample(preflight[-1])
            verify_displaced_pose(preflight, config)

        if profile["powered"]:
            print(f"Software cutoff: +/-{config['software_theta_limit_deg']} degrees; maximum profile PWM: 100.")
            confirmation = input("Type RUN V13 CALIBRATION to arm the motor: ").strip()
            if confirmation != "RUN V13 CALIBRATION":
                raise RuntimeError("Calibration run cancelled; motor was not armed")
            rows, termination = collect_powered(link, config, profile)
        else:
            if profile["preflight"] == "down":
                input("Press Enter to begin the motor-off recording: ")
            else:
                input("Press Enter, then release the pendulum immediately: ")
            rows = read_for(link, config, float(profile["duration_s"]))
            termination = "duration_complete"

        destination = save_run(config_path, config, args.profile, profile, rows, termination)
        print(f"Saved {len(rows)} samples to {destination}")
        print(f"Termination: {termination}")
    finally:
        link.close()


if __name__ == "__main__":
    main()
