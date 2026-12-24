"""Collect and analyze free-pendulum single-pulse actuator sweeps."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
sys.path.insert(0, str(PACKAGE_ROOT))

import asymmetric_fit
import delay_sweep as common


PROFILES = {
    "p60": ("RUN_P60", 60),
    "p80": ("RUN_P80", 80),
    "p100": ("RUN_P100", 100),
    "n60": ("RUN_N60", -60),
    "n80": ("RUN_N80", -80),
    "n100": ("RUN_N100", -100),
}
RECORD_SECONDS = 4.0
PULSE_START = 0.75
PULSE_END = 0.90


def firmware_info(serial_port, configuration):
    serial_port.reset_input_buffer()
    serial_port.write(b"INFO\n")
    serial_port.flush()
    deadline = common.time.monotonic() + 2
    while common.time.monotonic() < deadline:
        line = serial_port.readline().decode(errors="replace").strip()
        parts = line.split(",")
        if len(parts) == 4 and parts[:2] == ["READY", "ACTUATOR_SWEEP_V1"]:
            if int(parts[2]) != configuration["theta_zero_count"]:
                raise ValueError("Firmware and config theta zero counts differ")
            if int(parts[3]) != configuration["theta_direction"]:
                raise ValueError("Firmware and config theta directions differ")
            return line
    raise ValueError("Upload actuator_sweep/firmware/firmware.ino before collection")


def check_profile(raw, expected_pwm):
    common.validate_raw(raw)
    if len(raw) < 350 or raw[0, 0] > 50000 or not 3.9e6 < raw[-1, 0] < 4.1e6:
        raise ValueError("Expected a complete four-second recording at about 100 Hz")
    temporary = np.zeros((len(raw), 6))
    temporary[:, 0] = raw[:, 0] * 1e-6
    temporary[:, 5] = raw[:, 3] / 255
    windows = common.pulse_windows(temporary)
    if len(windows) != 1:
        raise ValueError("Expected exactly one pulse")
    start, end = windows[0]
    duration = temporary[end, 0] - temporary[start, 0]
    if not np.all(raw[start:end, 3] == expected_pwm):
        raise ValueError("Recorded PWM differs from selected profile")
    if not 0.13 <= duration <= 0.18 or not PULSE_START <= temporary[start, 0] <= PULSE_START + 0.04:
        raise ValueError("Recorded pulse timing differs from selected profile")


def collect(profile):
    configuration = common.config()
    common.raw_angles(np.zeros((2, 4)), configuration)
    command, pwm = PROFILES[profile]
    print("Both joints FREE. Arm near theta=0. Pendulum DOWN and settled.")
    print(f"Single pulse: {pwm:+d} PWM from {PULSE_START:.2f} to {PULSE_END:.2f} s; 30 degree cutoff.")
    if input("With the path clear and PSU ready, type RUN: ").strip() != "RUN":
        return
    destination = ROOT / "data" / datetime.now().strftime(f"%Y%m%d_%H%M%S_%f_{profile}")
    destination.mkdir(parents=True)
    metadata = {
        "status": "preflight",
        "profile": profile,
        "command": command,
        "pwm": pwm,
        "pulse_start_s": PULSE_START,
        "pulse_duration_s": PULSE_END - PULSE_START,
    }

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
            print("Rest check passed. Starting selected single pulse now.", flush=True)
            with (destination / "raw.csv").open("w", newline="") as output:
                writer = common.csv.writer(output)
                writer.writerow(["timestamp_us", "theta_raw", "alpha_raw", "pwm"])

                def record(row):
                    writer.writerow(row)
                    output.flush()

                raw, reason = common.capture(
                    serial_port,
                    command,
                    RECORD_SECONDS + 3,
                    on_row=record,
                    expected_begin=command,
                )
            metadata["stop_reason"] = reason
            if reason != "COMPLETE":
                raise ValueError(f"Test stopped: {reason}")
            check_profile(raw, pwm)
            measured = common.canonical(raw, configuration)
            common.write_csv(destination / "trial.csv", common.FIELDS, measured)
            metadata["status"] = "complete"
            save_metadata()
    except BaseException as error:
        metadata["status"] = "incomplete"
        metadata["error"] = f"{type(error).__name__}: {error}"
        save_metadata()
        print("Incomplete capture preserved at", destination)
        raise
    print("Sweep trial saved:", destination / "trial.csv")


def summarize(path):
    rows = common.load(path)
    metadata = json.loads((path.parent / "metadata.json").read_text())
    windows = common.pulse_windows(rows)
    if len(windows) != 1:
        raise ValueError(f"{path}: expected one pulse")
    start, end = windows[0]
    steady = rows[(rows[:, 0] >= 3.0) & (rows[:, 0] <= 3.5)]
    if len(steady) < 45:
        raise ValueError(f"{path}: final steady window is incomplete")
    initial_theta = rows[:50, 1].mean()
    sign = np.sign(metadata["pwm"])
    return {
        "profile": metadata["profile"],
        "pwm": metadata["pwm"],
        "input_area_s": float(np.sum(rows[start:end, 5] * np.diff(rows[start : end + 1, 0]))),
        "powered_theta_change_deg": float(np.rad2deg(rows[end, 1] - rows[start, 1])),
        "total_theta_shift_deg": float(np.rad2deg(steady[:, 1].mean() - initial_theta)),
        "direction_aligned_total_shift_deg": float(sign * np.rad2deg(steady[:, 1].mean() - initial_theta)),
        "peak_theta_speed_deg_s": float(np.rad2deg(np.max(np.abs(rows[:, 3])))),
        "peak_alpha_speed_deg_s": float(np.rad2deg(np.max(np.abs(rows[:, 4])))),
        "peak_alpha_departure_from_down_deg": float(np.rad2deg(np.max(np.abs(rows[:, 2] - np.pi)))),
        "file": str(path.resolve()),
    }


def linear_characterization(summaries, sign_name):
    selected = [item for item in summaries if (item["pwm"] > 0) == (sign_name == "positive")]
    selected.sort(key=lambda item: abs(item["pwm"]))
    x = np.array([abs(item["pwm"]) for item in selected], dtype=float)
    y = np.array([item["direction_aligned_total_shift_deg"] for item in selected])
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    residual = np.sum((y - fitted) ** 2)
    total = np.sum((y - y.mean()) ** 2)
    return {
        "slope_deg_per_pwm": float(slope),
        "intercept_deg": float(intercept),
        "estimated_deadzone_pwm": float(max(0.0, -intercept / slope)) if slope > 0 else None,
        "r_squared": float(1 - residual / total) if total > 0 else None,
    }


def analyze(paths):
    if len(paths) < 6:
        raise ValueError("Provide at least one completed trial for every sweep profile")
    summaries = [summarize(path.resolve()) for path in paths]
    profiles = {item["profile"] for item in summaries}
    if profiles != set(PROFILES):
        raise ValueError(f"Expected one trial for each profile: {sorted(PROFILES)}")
    summaries.sort(key=lambda item: item["pwm"])
    repeat_counts = {
        profile: sum(item["profile"] == profile for item in summaries) for profile in PROFILES
    }
    characterization = {
        "purpose": "model development after failed final validation; not validation data",
        "repeat_counts": repeat_counts,
        "trials": summaries,
        "positive": linear_characterization(summaries, "positive"),
        "negative": linear_characterization(summaries, "negative"),
    }
    destination = ROOT / "results" / datetime.now().strftime("analysis_%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True)
    (destination / "analysis.json").write_text(json.dumps(characterization, indent=2))
    common.write_csv(
        destination / "summary.csv",
        [
            "profile",
            "pwm",
            "input_area_s",
            "powered_theta_change_deg",
            "total_theta_shift_deg",
            "direction_aligned_total_shift_deg",
            "peak_theta_speed_deg_s",
            "peak_alpha_speed_deg_s",
            "peak_alpha_departure_from_down_deg",
            "file",
        ],
        [[item[key] for key in list(item)] for item in summaries],
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    colors = {"positive": "tab:blue", "negative": "tab:orange"}
    for sign_name in ("positive", "negative"):
        selected = [
            item
            for item in summaries
            if (item["pwm"] > 0) == (sign_name == "positive")
        ]
        x = np.array([abs(item["pwm"]) for item in selected], dtype=float)
        y = np.array([item["direction_aligned_total_shift_deg"] for item in selected])
        axis.scatter(x, y, s=55, color=colors[sign_name], label=f"{sign_name} trials")
        fit = characterization[sign_name]
        line_x = np.linspace(45, 105, 200)
        line_y = fit["slope_deg_per_pwm"] * line_x + fit["intercept_deg"]
        axis.plot(line_x, line_y, color=colors[sign_name], linestyle="--", label=f"{sign_name} linear fit")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(xlabel="Absolute PWM", ylabel="Direction-aligned settled theta shift (deg)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination / "actuator_response.png", dpi=160)
    plt.close(figure)
    print(json.dumps(characterization, indent=2))
    print("Sweep analysis saved:", destination)


def predict_safety():
    parameters_path = PACKAGE_ROOT / "final_validation" / "frozen_parameters.json"
    model_path = PACKAGE_ROOT / "final_validation" / "frozen_candidate.xml"
    parameters = json.loads(parameters_path.read_text())
    simulator = asymmetric_fit.AsymmetricSimulator(model_path)
    results = []
    for profile, (_, pwm) in PROFILES.items():
        times = np.arange(0.0, RECORD_SECONDS + 0.0001, 0.01)
        rows = np.zeros((len(times), 6))
        rows[:, 0] = times
        rows[:, 2] = np.pi
        rows[(times >= PULSE_START) & (times < PULSE_END), 5] = pwm / 255
        predicted = asymmetric_fit.simulate(simulator, rows, parameters)
        results.append(
            {
                "profile": profile,
                "pwm": pwm,
                "theta_min_deg": float(np.rad2deg(predicted[:, 1].min())),
                "theta_max_deg": float(np.rad2deg(predicted[:, 1].max())),
                "peak_theta_speed_deg_s": float(np.rad2deg(np.max(np.abs(predicted[:, 3])))),
                "peak_alpha_speed_deg_s": float(np.rad2deg(np.max(np.abs(predicted[:, 4])))),
            }
        )
    destination = ROOT / "design"
    destination.mkdir(exist_ok=True)
    (destination / "safety_predictions.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--profile", choices=PROFILES, required=True)
    analyze_parser = subparsers.add_parser("analyze")
    analyze_parser.add_argument("trials", nargs="+", type=Path)
    subparsers.add_parser("predict-safety")
    arguments = parser.parse_args()
    if arguments.command == "collect":
        collect(arguments.profile)
    elif arguments.command == "analyze":
        analyze(arguments.trials)
    else:
        predict_safety()


if __name__ == "__main__":
    main()
