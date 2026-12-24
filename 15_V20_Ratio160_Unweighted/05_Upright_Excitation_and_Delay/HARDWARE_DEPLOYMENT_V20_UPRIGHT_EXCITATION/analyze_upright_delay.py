"""Estimate command and effective response delay from upright-excitation logs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 20:
        raise ValueError(f"{path} has too few samples")
    numeric = {}
    for name in (
        "host_elapsed_s", "requested_pwm", "applied_pwm",
        "excitation_pwm_applied_to_request", "theta_dot_deg_s",
        "alpha_dot_deg_s", "theta_deg", "alpha_deg",
    ):
        numeric[name] = np.asarray([float(row[name]) for row in rows], dtype=float)
    return numeric


def lag_metrics(source, target, max_lag):
    rows = []
    for lag in range(max_lag + 1):
        left = source[: len(source) - lag] if lag else source
        right = target[lag:] if lag else target
        error = right - left
        rows.append({
            "lag_steps": lag,
            "rmse_pwm": float(np.sqrt(np.mean(error**2))),
            "exact_match_pct": float(100.0 * np.mean(error == 0.0)),
            "correlation": (
                float(np.corrcoef(left, right)[0, 1])
                if np.std(left) > 0 and np.std(right) > 0 else None
            ),
        })
    return rows


def response_lag(excitation, response, max_lag):
    rows = []
    for lag in range(max_lag + 1):
        left = excitation[: len(excitation) - lag] if lag else excitation
        right = response[lag:] if lag else response
        valid = np.abs(left) > 0.0
        if np.count_nonzero(valid) < 4 or np.std(right[valid]) == 0.0:
            correlation = None
        else:
            correlation = float(np.corrcoef(left[valid], right[valid])[0, 1])
        rows.append({"lag_steps": lag, "correlation": correlation})
    usable = [row for row in rows if row["correlation"] is not None]
    best = max(usable, key=lambda row: abs(row["correlation"])) if usable else None
    return rows, best


def pulse_responses(excitation, response, max_window=8):
    events = []
    active = excitation != 0.0
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    for start in starts:
        if start < 3 or start + max_window >= len(response):
            continue
        baseline = float(np.mean(response[start - 3:start]))
        segment = response[start:start + max_window] - baseline
        sign = int(np.sign(excitation[start]))
        signed = sign * segment
        events.append({
            "start_index": int(start),
            "sign": sign,
            "signed_peak_response": float(np.max(np.abs(signed))),
            "signed_response_by_step": [float(value) for value in signed],
        })
    return events


def analyze(path: Path, max_command_lag: int, max_response_lag: int):
    data = read_csv(path)
    dt = float(np.median(np.diff(data["host_elapsed_s"])))
    theta_acceleration = np.gradient(data["theta_dot_deg_s"], data["host_elapsed_s"])
    command_rows = lag_metrics(
        data["requested_pwm"], data["applied_pwm"], max_command_lag
    )
    command_best = min(command_rows, key=lambda row: row["rmse_pwm"])
    response_rows, response_best = response_lag(
        data["excitation_pwm_applied_to_request"],
        theta_acceleration,
        max_response_lag,
    )
    events = pulse_responses(
        data["excitation_pwm_applied_to_request"], theta_acceleration
    )
    return {
        "csv": str(path.resolve()),
        "samples": int(len(data["host_elapsed_s"])),
        "median_control_dt_s": dt,
        "excited_samples": int(
            np.count_nonzero(data["excitation_pwm_applied_to_request"])
        ),
        "pulse_event_count": len(events),
        "command_transport_lag_candidates": command_rows,
        "best_command_transport_lag_steps": int(command_best["lag_steps"]),
        "best_command_transport_lag_s": float(command_best["lag_steps"] * dt),
        "effective_theta_response_lag_candidates": response_rows,
        "best_effective_theta_response_lag_steps": (
            None if response_best is None else int(response_best["lag_steps"])
        ),
        "best_effective_theta_response_lag_s": (
            None if response_best is None else float(response_best["lag_steps"] * dt)
        ),
        "pulse_responses": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--glob", default="commissioning_*.csv")
    parser.add_argument("--output", type=Path, default=Path("upright_delay_analysis.json"))
    parser.add_argument("--max-command-lag", type=int, default=5)
    parser.add_argument("--max-response-lag", type=int, default=12)
    args = parser.parse_args()
    files = []
    for path in sorted(args.input_dir.glob(args.glob)):
        metadata_path = path.with_suffix(".json")
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("mode") == "upright-excitation":
            files.append(path)
    if not files:
        raise FileNotFoundError("No upright-excitation commissioning pairs found")
    runs = [analyze(path, args.max_command_lag, args.max_response_lag) for path in files]
    command_lags = [row["best_command_transport_lag_steps"] for row in runs]
    response_lags = [
        row["best_effective_theta_response_lag_steps"] for row in runs
        if row["best_effective_theta_response_lag_steps"] is not None
    ]
    recommended_command_lag = Counter(command_lags).most_common(1)[0][0]
    report = {
        "run_count": len(runs),
        "total_pulse_events": int(sum(row["pulse_event_count"] for row in runs)),
        "recommended_command_delay_steps": int(recommended_command_lag),
        "recommended_command_queue_observation_steps": int(
            max(1, recommended_command_lag)
        ),
        "median_effective_theta_response_lag_steps": (
            None if not response_lags else float(np.median(response_lags))
        ),
        "interpretation": (
            "Command delay is inferred from requested PWM versus later applied PWM. "
            "Effective theta-response lag also includes motor, plant, encoder, and "
            "velocity-filter dynamics and must not be used as pure transport delay."
        ),
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
