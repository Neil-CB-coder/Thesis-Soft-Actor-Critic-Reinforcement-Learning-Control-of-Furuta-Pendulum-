"""Collect one staged high-speed hardware-identification pulse."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import delay_sweep as common


ROOT = Path(__file__).resolve().parent
PROFILES = {
    "P120": (120, 0.12),
    "N120": (-120, 0.12),
    "P160": (160, 0.10),
    "N140": (-140, 0.10),
    "N160": (-160, 0.10),
    "P200": (200, 0.08),
    "N200": (-200, 0.08),
}
RECORD_SECONDS = 4.0


def firmware_info(serial_port, configuration):
    serial_port.reset_input_buffer()
    serial_port.write(b"INFO\n")
    serial_port.flush()
    deadline = common.time.monotonic() + 2
    while common.time.monotonic() < deadline:
        line = serial_port.readline().decode(errors="replace").strip()
        parts = line.split(",")
        if len(parts) == 6 and parts[:2] == ["READY", "HIGH_SPEED_ID_V1"]:
            expected = (
                configuration["theta_zero_count"],
                configuration["theta_direction"],
                configuration["alpha_down_count"],
                configuration["alpha_raw_clockwise_sign"],
            )
            if tuple(int(v) for v in parts[2:]) != expected:
                raise ValueError("Firmware calibration differs from config.json")
            return line
    raise ValueError("Upload hardware_high_speed_validation/firmware/firmware.ino")


def validate_profile(raw, profile):
    common.validate_raw(raw)
    if len(raw) < 350 or not 3.9e6 < raw[-1, 0] < 4.1e6:
        raise ValueError("Expected a complete four-second recording at about 100 Hz")
    pwm, duration = PROFILES[profile]
    active = np.flatnonzero(raw[:, 3] != 0)
    if not len(active):
        raise ValueError("No powered samples were recorded")
    if not np.all(raw[active, 3] == pwm):
        raise ValueError("Recorded PWM differs from the selected profile")
    onset = raw[active[0], 0] * 1e-6
    measured_duration = (raw[active[-1], 0] - raw[active[0], 0]) * 1e-6 + 0.01
    if not 0.75 <= onset <= 0.79:
        raise ValueError("Pulse onset differs from the staged profile")
    if abs(measured_duration - duration) > 0.025:
        raise ValueError("Pulse duration differs from the staged profile")


def summarize(rows, profile, reason, rest_check):
    return {
        "profile": profile,
        "stop_reason": reason,
        "complete": reason == "COMPLETE",
        "rest_check": rest_check,
        "max_abs_theta_deg": float(np.rad2deg(np.max(np.abs(rows[:, 1])))),
        "peak_abs_theta_dot_deg_s": float(np.rad2deg(np.max(np.abs(rows[:, 3])))),
        "peak_abs_alpha_dot_deg_s": float(np.rad2deg(np.max(np.abs(rows[:, 4])))),
        "final_theta_deg": float(np.rad2deg(rows[-1, 1])),
        "samples": int(len(rows)),
    }


def collect(profile):
    configuration = common.config()
    common.raw_angles(np.zeros((2, 4)), configuration)
    command = f"RUN_{profile}"
    print(f"Profile {profile}: PWM {PROFILES[profile][0]}, "
          f"duration {PROFILES[profile][1]:.2f} s, firmware cutoff +/-25 deg.")
    print("Both joints free, theta near zero, pendulum down and settled.")
    if input("With USB connected, path clear, and PSU ready, type RUN: ").strip() != "RUN":
        print("Cancelled before motor command.")
        return

    destination = ROOT / "data" / datetime.now().strftime(
        f"{profile}_%Y%m%d_%H%M%S_%f"
    )
    destination.mkdir(parents=True)
    metadata = {"profile": profile, "command": command, "status": "preflight"}

    def save_metadata():
        (destination / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    save_metadata()
    try:
        with common.port() as serial_port:
            metadata["firmware"] = firmware_info(serial_port, configuration)
            rest, _ = common.capture(
                serial_port, "STREAM", 1.2, expected_begin="STREAM"
            )
            common.write_csv(
                destination / "preflight_raw.csv",
                ["timestamp_us", "theta_raw", "alpha_raw", "pwm"],
                rest,
            )
            rest_check = common.check_rest(rest, configuration)
            metadata["rest_check"] = rest_check
            metadata["status"] = "recording"
            save_metadata()
            print("Rest check passed. Starting pulse now.", flush=True)
            with (destination / "raw.csv").open(
                "w", newline="", encoding="utf-8"
            ) as output:
                writer = csv.writer(output)
                writer.writerow(["timestamp_us", "theta_raw", "alpha_raw", "pwm"])

                def record(row):
                    writer.writerow(row)
                    output.flush()

                raw, reason = common.capture(
                    serial_port,
                    command,
                    RECORD_SECONDS + 2.0,
                    on_row=record,
                    expected_begin=command,
                )
            metadata["stop_reason"] = reason
            common.validate_raw(raw)
            measured = common.canonical(raw, configuration)
            common.write_csv(destination / "trial.csv", common.FIELDS, measured)
            if reason == "COMPLETE":
                validate_profile(raw, profile)
            summary = summarize(measured, profile, reason, rest_check)
            (destination / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            metadata["status"] = "complete" if reason == "COMPLETE" else "safety_stop"
            save_metadata()
            print(json.dumps(summary, indent=2))
            if reason != "COMPLETE":
                raise ValueError(f"Test stopped safely: {reason}")
    except BaseException as error:
        metadata["status"] = "incomplete"
        metadata["error"] = f"{type(error).__name__}: {error}"
        save_metadata()
        print("Capture preserved at", destination)
        raise
    print("Saved:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=tuple(PROFILES))
    collect(parser.parse_args().profile)


if __name__ == "__main__":
    main()
