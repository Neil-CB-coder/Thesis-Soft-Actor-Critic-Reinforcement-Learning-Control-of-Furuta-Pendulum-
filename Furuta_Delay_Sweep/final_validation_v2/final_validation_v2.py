"""Collect and assess the frozen V2 spring-friction validation input."""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
sys.path.insert(0, str(PACKAGE_ROOT))

import delay_sweep as common
import spring_friction_fit


COMMAND = "RUN_FINAL_V2"
RECORD_SECONDS = 6.0
FROZEN_PARAMETERS = ROOT / "frozen_parameters.json"
FROZEN_MODEL = ROOT / "frozen_candidate.xml"
FROZEN_MAP = ROOT / "frozen_actuator_map.json"
SIMULATOR_CODE = PACKAGE_ROOT / "spring_friction_fit.py"
PULSES = ((0.75, 0.90, 90), (1.75, 1.95, -75), (2.75, 2.90, 70))
THRESHOLDS = {
    "theta_rmse_deg": 2.0,
    "alpha_rmse_deg": 3.0,
    "theta_dot_rmse_deg_s": 12.0,
    "alpha_dot_rmse_deg_s": 25.0,
    "final_theta_shift_error_deg": 2.0,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters():
    return json.loads(FROZEN_PARAMETERS.read_text())


def planned_rows():
    times = np.arange(0.0, RECORD_SECONDS + 0.0001, 0.01)
    rows = np.zeros((len(times), 6))
    rows[:, 0] = times
    rows[:, 2] = np.pi
    for start, end, pwm in PULSES:
        rows[(times >= start) & (times < end), 5] = pwm / 255
    return rows


def firmware_info(serial_port, configuration):
    serial_port.reset_input_buffer()
    serial_port.write(b"INFO\n")
    serial_port.flush()
    deadline = common.time.monotonic() + 2
    while common.time.monotonic() < deadline:
        line = serial_port.readline().decode(errors="replace").strip()
        parts = line.split(",")
        if len(parts) == 4 and parts[:2] == ["READY", "FINAL_VALIDATION_V2"]:
            if int(parts[2]) != configuration["theta_zero_count"]:
                raise ValueError("Firmware and config theta zero counts differ")
            if int(parts[3]) != configuration["theta_direction"]:
                raise ValueError("Firmware and config theta directions differ")
            return line
    raise ValueError("Upload final_validation_v2/firmware/firmware.ino before collection")


def check_profile(raw):
    common.validate_raw(raw)
    if len(raw) < 550 or raw[0, 0] > 50000 or not 5.9e6 < raw[-1, 0] < 6.1e6:
        raise ValueError("Expected a complete six-second recording at about 100 Hz")
    temporary = np.zeros((len(raw), 6))
    temporary[:, 0] = raw[:, 0] * 1e-6
    temporary[:, 5] = raw[:, 3] / 255
    windows = common.pulse_windows(temporary)
    if len(windows) != len(PULSES):
        raise ValueError("Expected exactly three frozen validation pulses")
    for (sample_start, sample_end), (start, end, pwm) in zip(windows, PULSES):
        duration = temporary[sample_end, 0] - temporary[sample_start, 0]
        if not np.all(raw[sample_start:sample_end, 3] == pwm):
            raise ValueError("Recorded PWM differs from the frozen validation input")
        expected_duration = end - start
        if not expected_duration - 0.02 <= duration <= expected_duration + 0.03:
            raise ValueError("Recorded pulse duration differs from the frozen validation input")
        if not start <= temporary[sample_start, 0] <= start + 0.04:
            raise ValueError("Recorded pulse onset differs from the frozen validation input")


def final_shift(rows):
    windows = common.pulse_windows(rows)
    start = rows[windows[-1][1], 0] + 2.5
    mask = (rows[:, 0] >= start) & (rows[:, 0] <= start + 0.5)
    if np.count_nonzero(mask) < 45:
        raise ValueError("Final comparison window is incomplete")
    return float(np.rad2deg(rows[mask, 1].mean() - rows[:50, 1].mean()))


def frozen_hashes():
    return {
        "model_sha256": digest(FROZEN_MODEL),
        "parameters_sha256": digest(FROZEN_PARAMETERS),
        "actuator_map_sha256": digest(FROZEN_MAP),
        "simulator_code_sha256": digest(SIMULATOR_CODE),
    }


def simulate(rows):
    return spring_friction_fit.SpringFrictionSimulator(FROZEN_MODEL).run(rows, parameters())


def assess(destination, measured):
    predicted = simulate(measured)
    common.report(destination, "final_validation_v2", measured, predicted)
    rmse = np.rad2deg(np.sqrt(np.mean((measured[:, 1:5] - predicted[:, 1:5]) ** 2, axis=0)))
    values = {
        "theta_rmse_deg": float(rmse[0]),
        "alpha_rmse_deg": float(rmse[1]),
        "theta_dot_rmse_deg_s": float(rmse[2]),
        "alpha_dot_rmse_deg_s": float(rmse[3]),
        "measured_final_theta_shift_deg": final_shift(measured),
        "predicted_final_theta_shift_deg": final_shift(predicted),
    }
    values["final_theta_shift_error_deg"] = abs(
        values["measured_final_theta_shift_deg"] - values["predicted_final_theta_shift_deg"]
    )
    checks = {name: values[name] <= limit for name, limit in THRESHOLDS.items()}
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "frozen_before_collection": True,
        "refitting_permitted": False,
        **frozen_hashes(),
        "trial_sha256": digest(destination / "trial.csv"),
        "thresholds": THRESHOLDS,
        "values": values,
        "checks": checks,
    }
    (destination / "assessment.json").write_text(json.dumps(result, indent=2))
    print("Final V2 validation status:", result["status"])
    print(json.dumps(values, indent=2))


def design():
    predicted = simulate(planned_rows())
    destination = ROOT / "design"
    destination.mkdir(exist_ok=True)
    common.write_csv(destination / "predicted_trial.csv", common.FIELDS, predicted)
    summary = {
        "firmware": "FINAL_VALIDATION_V2",
        "input": [
            {"start_s": start, "duration_s": end - start, "pwm": pwm}
            for start, end, pwm in PULSES
        ],
        "predicted_theta_min_deg": float(np.rad2deg(predicted[:, 1].min())),
        "predicted_theta_max_deg": float(np.rad2deg(predicted[:, 1].max())),
        "predicted_alpha_min_deg": float(np.rad2deg(predicted[:, 2].min())),
        "predicted_alpha_max_deg": float(np.rad2deg(predicted[:, 2].max())),
        "predicted_peak_theta_speed_deg_s": float(np.rad2deg(np.max(np.abs(predicted[:, 3])))),
        "predicted_peak_alpha_speed_deg_s": float(np.rad2deg(np.max(np.abs(predicted[:, 4])))),
        "predicted_final_theta_shift_deg": final_shift(predicted),
        "firmware_theta_cutoff_deg": 30.0,
        "thresholds_frozen_before_collection": THRESHOLDS,
        **frozen_hashes(),
    }
    (destination / "design.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def collect():
    configuration = common.config()
    common.raw_angles(np.zeros((2, 4)), configuration)
    print("Both joints FREE. Arm near theta=0. Pendulum DOWN and settled.")
    print("Frozen V2: +90, -75, +70 PWM; 30 degree cutoff; six-second recording.")
    if input("With the path clear and PSU ready, type RUN: ").strip() != "RUN":
        return
    destination = ROOT / "data" / datetime.now().strftime("final_v2_%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True)
    metadata = {"status": "preflight", "command": COMMAND, **frozen_hashes()}

    def save_metadata():
        (destination / "metadata.json").write_text(json.dumps(metadata, indent=2))

    save_metadata()
    try:
        with common.port() as serial_port:
            metadata["firmware"] = firmware_info(serial_port, configuration)
            rest, _ = common.capture(serial_port, "STREAM", 1.2, expected_begin="STREAM")
            common.write_csv(
                destination / "preflight_raw.csv",
                ["timestamp_us", "theta_raw", "alpha_raw", "pwm"],
                rest,
            )
            metadata["rest_check"] = common.check_rest(rest, configuration)
            metadata["status"] = "recording"
            save_metadata()
            print("Rest check passed. Starting frozen V2 validation input now.", flush=True)
            with (destination / "raw.csv").open("w", newline="") as output:
                writer = common.csv.writer(output)
                writer.writerow(["timestamp_us", "theta_raw", "alpha_raw", "pwm"])

                def record(row):
                    writer.writerow(row)
                    output.flush()

                raw, reason = common.capture(
                    serial_port,
                    COMMAND,
                    RECORD_SECONDS + 3,
                    on_row=record,
                    expected_begin=COMMAND,
                )
            metadata["stop_reason"] = reason
            if reason != "COMPLETE":
                raise ValueError(f"Test stopped: {reason}")
            check_profile(raw)
            measured = common.canonical(raw, configuration)
            common.write_csv(destination / "trial.csv", common.FIELDS, measured)
            metadata["status"] = "complete"
            save_metadata()
        assess(destination, measured)
    except BaseException as error:
        metadata["status"] = "incomplete"
        metadata["error"] = f"{type(error).__name__}: {error}"
        save_metadata()
        print("Incomplete capture preserved at", destination)
        raise
    print("Final V2 validation saved:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "collect"))
    arguments = parser.parse_args()
    if arguments.command == "design":
        design()
    else:
        collect()


if __name__ == "__main__":
    main()
