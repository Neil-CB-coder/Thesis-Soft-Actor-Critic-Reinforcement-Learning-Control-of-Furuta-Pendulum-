"""Measure Pi-requested to Nano-applied PWM latency from a hardware CSV."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-lag", type=int, default=5)
    args = parser.parse_args()

    with args.csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < args.max_lag + 2:
        raise ValueError("Hardware CSV is too short for latency analysis")

    requested = np.asarray([int(row["requested_pwm"]) for row in rows])
    applied = np.asarray([int(row["applied_pwm"]) for row in rows])
    device_us = np.asarray([int(row["device_us"]) for row in rows], dtype=np.int64)
    host_s = np.asarray([float(row["host_elapsed_s"]) for row in rows])
    sequence = np.asarray([int(row["sequence"]) for row in rows], dtype=np.int64)

    lag_results = []
    for lag in range(args.max_lag + 1):
        expected = requested[: len(requested) - lag or None]
        observed = applied[lag:]
        error = observed - expected
        lag_results.append({
            "lag_samples": lag,
            "comparison_count": int(len(error)),
            "exact_match_pct": float(100.0 * np.mean(error == 0)),
            "mean_absolute_pwm_error": float(np.mean(np.abs(error))),
            "max_absolute_pwm_error": int(np.max(np.abs(error))),
        })

    best = min(
        lag_results,
        key=lambda item: (
            item["mean_absolute_pwm_error"],
            -item["exact_match_pct"],
        ),
    )
    device_dt_ms = np.diff(device_us) / 1000.0
    host_dt_ms = np.diff(host_s) * 1000.0
    sequence_steps = np.diff(sequence)
    summary = {
        "source_csv": str(args.csv_path.resolve()),
        "samples": len(rows),
        "best_lag_samples": best["lag_samples"],
        "best_lag_ms_from_device_period": float(
            best["lag_samples"] * np.median(device_dt_ms)
        ),
        "device_period_ms_median": float(np.median(device_dt_ms)),
        "device_period_ms_min": float(np.min(device_dt_ms)),
        "device_period_ms_max": float(np.max(device_dt_ms)),
        "host_receive_period_ms_median": float(np.median(host_dt_ms)),
        "host_receive_period_ms_p95": float(np.percentile(host_dt_ms, 95)),
        "sequence_increment_one_pct": float(100.0 * np.mean(sequence_steps == 1)),
        "lag_comparison": lag_results,
        "interpretation": (
            "A best lag of 1 means the command computed from sample k is reported "
            "as applied in telemetry sample k+1."
        ),
    }

    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
