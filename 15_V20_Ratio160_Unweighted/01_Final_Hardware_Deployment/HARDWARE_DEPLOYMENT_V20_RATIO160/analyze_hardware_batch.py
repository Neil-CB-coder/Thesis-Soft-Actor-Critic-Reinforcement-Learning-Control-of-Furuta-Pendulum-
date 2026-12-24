"""Analyze repeated V20 ratio-1.60 hardware commissioning logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts, ends))


def rms(values: np.ndarray) -> float | None:
    return float(np.sqrt(np.mean(values**2))) if values.size else None


def analyze(csv_path: Path, json_path: Path) -> dict:
    data = np.genfromtxt(
        csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    metadata = json.loads(json_path.read_text(encoding="utf-8"))
    time_s = np.asarray(data["host_elapsed_s"], dtype=float)
    dt = float(np.median(np.diff(time_s)))
    theta = np.asarray(data["theta_deg"], dtype=float)
    alpha = np.asarray(data["alpha_deg"], dtype=float)
    theta_dot = np.asarray(data["theta_dot_deg_s"], dtype=float)
    alpha_dot = np.asarray(data["alpha_dot_deg_s"], dtype=float)
    requested_pwm = np.asarray(data["requested_pwm"], dtype=float)
    fault = np.asarray(data["fault"], dtype=int)
    guard = np.asarray(data["theta_guard_warning_active"], dtype=bool)

    abs_alpha = np.abs(alpha)
    capture = abs_alpha <= 30.0
    upright = abs_alpha <= 10.0
    strict_stable = (
        upright
        & (np.abs(alpha_dot) <= 20.0)
        & (np.abs(theta) <= 30.0)
        & (np.abs(theta_dot) <= 45.0)
    )
    capture_segments = segments(capture)
    upright_segments = segments(upright)
    stable_segments = segments(strict_stable)
    first_capture = capture_segments[0][0] if capture_segments else None
    first_upright = upright_segments[0][0] if upright_segments else None
    capture_losses = max(0, len(capture_segments) - 1)

    upright_theta = theta[upright]
    upright_alpha = alpha[upright]
    upright_alpha_dot = alpha_dot[upright]
    contiguous_upright = upright[:-1] & upright[1:]
    pwm_deltas = np.diff(requested_pwm)[contiguous_upright]

    longest_strict_stable_s = float(
        max((end - start) for start, end in stable_segments) * dt
        if stable_segments else 0.0
    )
    qualified = bool(
        capture_segments
        and capture_losses == 0
        and longest_strict_stable_s >= 8.0
        and np.count_nonzero(fault) == 0
        and np.count_nonzero(guard) == 0
    )

    return {
        "stem": csv_path.stem,
        "csv": str(csv_path),
        "json": str(json_path),
        "samples_csv": int(len(data)),
        "samples_json": int(metadata["samples"]),
        "duration_s": float(time_s[-1]),
        "termination_reason": metadata["termination_reason"],
        "fault_samples": int(np.count_nonzero(fault)),
        "theta_guard_samples": int(np.count_nonzero(guard)),
        "initial_theta_deg": float(theta[0]),
        "initial_alpha_deg": float(alpha[0]),
        "swing_up_success": bool(capture_segments),
        "first_capture_time_s": (
            float(time_s[first_capture]) if first_capture is not None else None
        ),
        "first_capture_theta_deg": (
            float(theta[first_capture]) if first_capture is not None else None
        ),
        "first_capture_theta_dot_deg_s": (
            float(theta_dot[first_capture]) if first_capture is not None else None
        ),
        "first_capture_alpha_deg": (
            float(alpha[first_capture]) if first_capture is not None else None
        ),
        "first_capture_alpha_dot_deg_s": (
            float(alpha_dot[first_capture]) if first_capture is not None else None
        ),
        "first_capture_requested_pwm": (
            int(requested_pwm[first_capture]) if first_capture is not None else None
        ),
        "first_upright_time_s": (
            float(time_s[first_upright]) if first_upright is not None else None
        ),
        "first_upright_theta_deg": (
            float(theta[first_upright]) if first_upright is not None else None
        ),
        "first_upright_theta_dot_deg_s": (
            float(theta_dot[first_upright]) if first_upright is not None else None
        ),
        "first_upright_alpha_deg": (
            float(alpha[first_upright]) if first_upright is not None else None
        ),
        "first_upright_alpha_dot_deg_s": (
            float(alpha_dot[first_upright]) if first_upright is not None else None
        ),
        "first_upright_requested_pwm": (
            int(requested_pwm[first_upright]) if first_upright is not None else None
        ),
        "first_strict_stable_time_s": (
            float(time_s[stable_segments[0][0]]) if stable_segments else None
        ),
        "capture_count": int(len(capture_segments)),
        "capture_loss_count": int(capture_losses),
        "capture_time_s": float(np.count_nonzero(capture) * dt),
        "longest_capture_s": float(
            max((end - start) for start, end in capture_segments) * dt
            if capture_segments else 0.0
        ),
        "upright_time_s": float(np.count_nonzero(upright) * dt),
        "longest_upright_s": float(
            max((end - start) for start, end in upright_segments) * dt
            if upright_segments else 0.0
        ),
        "strict_stable_time_s": float(
            np.count_nonzero(strict_stable) * dt
        ),
        "longest_strict_stable_s": longest_strict_stable_s,
        "qualified_centered_stabilization": qualified,
        "upright_theta_mean_deg": (
            float(np.mean(upright_theta)) if upright_theta.size else None
        ),
        "upright_theta_median_deg": (
            float(np.median(upright_theta)) if upright_theta.size else None
        ),
        "upright_theta_rmse_deg": rms(upright_theta),
        "upright_theta_within_30_pct": (
            float(100.0 * np.mean(np.abs(upright_theta) <= 30.0))
            if upright_theta.size else None
        ),
        "upright_alpha_rmse_deg": rms(upright_alpha),
        "upright_alpha_dot_rms_deg_s": rms(upright_alpha_dot),
        "upright_pwm_delta_rms": rms(pwm_deltas),
        "upright_mean_abs_pwm": (
            float(np.mean(np.abs(requested_pwm[upright])))
            if np.any(upright) else None
        ),
        "max_abs_theta_deg": float(np.max(np.abs(theta))),
    }


def aggregate(rows: list[dict]) -> dict:
    def values(name):
        return np.asarray(
            [row[name] for row in rows if row[name] is not None], dtype=float
        )

    summary = {
        "runs": len(rows),
        "swing_up_success_rate_pct": float(
            100.0 * np.mean([row["swing_up_success"] for row in rows])
        ),
        "zero_capture_loss_rate_pct": float(
            100.0 * np.mean([row["capture_loss_count"] == 0 for row in rows])
        ),
        "fault_free_rate_pct": float(
            100.0 * np.mean([row["fault_samples"] == 0 for row in rows])
        ),
        "guard_free_rate_pct": float(
            100.0
            * np.mean([row["theta_guard_samples"] == 0 for row in rows])
        ),
        "qualified_centered_stabilization_rate_pct": float(
            100.0
            * np.mean([row["qualified_centered_stabilization"] for row in rows])
        ),
        "all_upright_theta_bias_same_sign": bool(
            all(row["upright_theta_mean_deg"] < 0.0 for row in rows)
            or all(row["upright_theta_mean_deg"] > 0.0 for row in rows)
        ),
    }
    for name in (
        "first_capture_time_s",
        "first_upright_time_s",
        "capture_loss_count",
        "capture_time_s",
        "longest_capture_s",
        "upright_time_s",
        "longest_upright_s",
        "strict_stable_time_s",
        "longest_strict_stable_s",
        "upright_theta_mean_deg",
        "upright_theta_rmse_deg",
        "upright_theta_within_30_pct",
        "upright_alpha_rmse_deg",
        "upright_alpha_dot_rms_deg_s",
        "upright_pwm_delta_rms",
        "upright_mean_abs_pwm",
        "max_abs_theta_deg",
    ):
        data = values(name)
        summary[f"{name}_mean"] = float(np.mean(data))
        summary[f"{name}_std"] = float(np.std(data, ddof=0))
        summary[f"{name}_min"] = float(np.min(data))
        summary[f"{name}_max"] = float(np.max(data))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--latest", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    csv_paths = sorted(
        args.log_dir.glob("commissioning_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[: args.latest]
    if len(csv_paths) != args.latest:
        raise RuntimeError(
            f"Expected {args.latest} CSV files, found {len(csv_paths)}"
        )
    rows = []
    for csv_path in reversed(csv_paths):
        json_path = csv_path.with_suffix(".json")
        if not json_path.exists():
            raise FileNotFoundError(json_path)
        rows.append(analyze(csv_path, json_path))
    report = {"runs": rows, "aggregate": aggregate(rows)}
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
